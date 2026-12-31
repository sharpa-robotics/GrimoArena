#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Install the pinned InternW0-Delta checkout into this policy's uv environment.
set -euo pipefail
cd "$(dirname "$0")"

repo=https://github.com/Sage-PhysicalAI/InternW0-Delta.git
commit=813b1d227908220804401e6b20ea577cd1eacd06
src=.upstream
uv_bin="${UV_BIN:-uv}"
command -v "$uv_bin" >/dev/null || { echo "Set UV_BIN to your uv executable or put uv on PATH." >&2; exit 1; }

if [[ ! -e "$src" ]]; then
    git clone --filter=blob:none --no-checkout "${INTERNW0_SOURCE_URL:-$repo}" "$src"
fi
[[ -d "$src/.git" ]] || { echo "Expected a git clone of $repo at $PWD/$src" >&2; exit 1; }
if ! git -C "$src" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$src" fetch --depth 1 origin "$commit"
fi
git -C "$src" checkout --detach "$commit"
test "$(git -C "$src" rev-parse HEAD)" = "$commit"

DS_BUILD_OPS=0 "$uv_bin" sync --frozen --python "${INTERNW0_PYTHON:-3.11}"
# eval/ sits at the checkout root, outside the editable wam package; at run time the launcher adds it the same way.
PYTHONPATH="$PWD/$src" .venv/bin/python - <<'PY'
import deepspeed
import torch
from eval.robotwin.policy import build_robotwin_shared_runtime
from wam.training.config_validation import validate_training_config

assert torch.__version__ == "2.10.0+cu128", torch.__version__
assert callable(build_robotwin_shared_runtime) and callable(validate_training_config)
print(f"InternW0-Delta ready (torch {torch.__version__}, CUDA {torch.version.cuda})")
PY
# Run the policy from the Arena root with PYTHONPATH=.
