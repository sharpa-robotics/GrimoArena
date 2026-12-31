#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Install the pinned official OpenWAM checkout into this policy's uv environment.
set -euo pipefail
cd "$(dirname "$0")"

repo=https://github.com/OpenWAM-Official/OpenWAM.git
commit=1dcaeea76501f2431286b511284a671778645996
src=.upstream
uv_bin="${UV_BIN:-uv}"
command -v "$uv_bin" >/dev/null || { echo "Set UV_BIN to your uv executable or put uv on PATH." >&2; exit 1; }

if [[ ! -e "$src" ]]; then
    git clone --filter=blob:none --no-checkout --depth 1 "$repo" "$src"
fi
[[ -d "$src/.git" && "$(git -C "$src" remote get-url origin)" == "$repo" ]] || {
    echo "Expected a clone of $repo at $PWD/$src" >&2
    exit 1
}
if ! git -C "$src" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$src" fetch --depth 1 origin "$commit"
fi
git -C "$src" checkout --detach "$commit"
test "$(git -C "$src" rev-parse HEAD)" = "$commit"

DS_BUILD_OPS=0 "$uv_bin" sync --frozen --python "${OPENWAM_PYTHON:-3.10}"
.venv/bin/python - <<'PY'
import torch
from openwam.deploy.engine import JointInferenceEngine

assert torch.__version__ == "2.7.1+cu128", torch.__version__
assert callable(JointInferenceEngine.generate)
print(f"OpenWAM ready (torch {torch.__version__}, CUDA {torch.version.cuda})")
PY
