#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
policy_dir="$(cd "$(dirname "$0")/.." && pwd)"
repo_root="$(cd "$policy_dir/../.." && pwd)"
cd "$repo_root"
python="${OPENWAM_CPU_PYTHON:-$repo_root/.venv/bin/python}"
report_dir="${OPENWAM_CPU_REPORT_DIR:-$repo_root/artifacts/local-cpu}"
mkdir -p "$report_dir"
export CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
"$python" -m pytest --confcutdir=sharpa_policy_zoo/openwam/tests_cpu \
    sharpa_policy_zoo/openwam/tests_cpu -q --junitxml="$report_dir/mobile.xml"
"$python" -m pytest --confcutdir=sharpa_policy_protocol/tests \
    sharpa_policy_protocol/tests/test_protocol.py -q --junitxml="$report_dir/protocol.xml"
"$python" - <<'PY'
import torch
assert not torch.cuda.is_initialized()
print(f"CPU checks completed with torch {torch.__version__}; no CUDA context initialized")
PY
