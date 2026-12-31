#!/usr/bin/env bash
# Smoke-test the native 66-joint OpenWAM adapter on one GPU.
set -euo pipefail

policy_dir="$(cd "$(dirname "$0")/.." && pwd)"
arena_root="$(cd "$policy_dir/../.." && pwd)"
export PYTHONPATH="$arena_root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "$policy_dir/.venv/bin/python" -m sharpa_policy_zoo.openwam.test.test_d01_policy \
    --weights-dir "${WEIGHTS_DIR:?Set WEIGHTS_DIR to the read-only Foundation assets}" \
    --cache-dir "${CACHE_DIR:?Set CACHE_DIR to your own cache}" "$@"
