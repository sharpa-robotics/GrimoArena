#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Convert a JAX pi0_base or pi05_base checkpoint (the directory that contains params/) to PyTorch model.safetensors.
# Usage: [PYTHON=<pi0 env python>] convert_base_weights.sh <jax_checkpoint_dir> <output_dir> [openpi config name]
# PYTHON defaults to the .venv in this directory.
set -euo pipefail
jax_checkpoint_dir="$(realpath "$1")"
output_dir="$(realpath -m "$2")"
# pi0_aloha_sim and pi05_aloha use the base Pi0Config (action_dim 32, horizon 50) of pi0_base and pi05_base.
config_name="${3:-pi0_aloha_sim}"
here="$(cd "$(dirname "$0")" && pwd)"
python="${PYTHON:-${here}/.venv/bin/python}"
# The conversion is host-memory work; keep JAX off the GPUs, where it would preallocate 75% of each visible one.
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
# Same openpi commit as the environment, read from this directory's pyproject.toml.
openpi_commit="$("${python}" -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["tool"]["uv"]["sources"]["openpi"]["rev"])' "${here}/pyproject.toml")"
source_dir="$(mktemp -d)"
trap 'rm -rf "${source_dir}"' EXIT
# The conversion script ships in openpi's examples/, which the installed package does not contain.
GIT_LFS_SKIP_SMUDGE=1 git clone --quiet --filter=blob:none https://github.com/Physical-Intelligence/openpi.git "${source_dir}"
git -C "${source_dir}" checkout --quiet "${openpi_commit}"
"${python}" "${source_dir}/examples/convert_jax_model_to_pytorch.py" \
    --checkpoint_dir "${jax_checkpoint_dir}" \
    --config_name "${config_name}" \
    --output_path "${output_dir}"
ls -l "${output_dir}"
