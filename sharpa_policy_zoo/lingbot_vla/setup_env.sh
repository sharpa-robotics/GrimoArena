#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Check out LingBot-VLA at the pinned commit into .upstream/ and create sharpa_policy_zoo/lingbot_vla/.venv with it
# (editable), LeRobot v0.4.2 and FlashAttention 2.8.3. The checkout also provides LingBot-VLA's training script and
# recipe, which the package omits.
# FLASH_ATTN_WHEEL may name a local copy of the FlashAttention wheel when GitHub downloads are slow.
set -euo pipefail
cd "$(dirname "$0")"
lingbot_commit="4eb34b7693a0565c67433f8fac9c59a2e67eb60b"
if [ ! -d .upstream/.git ]; then
    git clone --quiet --filter=blob:none --no-checkout https://github.com/Robbyant/lingbot-vla .upstream
fi
git -C .upstream fetch --quiet origin "${lingbot_commit}" 2>/dev/null || true
git -C .upstream checkout --quiet --detach "${lingbot_commit}"
test "$(git -C .upstream rev-parse HEAD)" = "${lingbot_commit}"
wheel="flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
wheel_sha256="f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb"
mkdir -p .wheels
if [ ! -f ".wheels/${wheel}" ]; then
    if [ -n "${FLASH_ATTN_WHEEL:-}" ]; then
        cp "${FLASH_ATTN_WHEEL}" ".wheels/${wheel}.part"
    else
        curl -L --fail -o ".wheels/${wheel}.part" \
            "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${wheel}"
    fi
    mv ".wheels/${wheel}.part" ".wheels/${wheel}"
fi
echo "${wheel_sha256}  .wheels/${wheel}" | sha256sum --check --quiet
uv sync --python 3.12
.venv/bin/python -c "import flash_attn, lingbotvla, torch; print('lingbot_vla environment ready; torch', torch.__version__, 'CUDA', torch.version.cuda)"
echo "Next: download Qwen/Qwen2.5-VL-3B-Instruct and robbyant/lingbot-vla-4b"
