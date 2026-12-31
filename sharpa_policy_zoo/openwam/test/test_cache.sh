#!/usr/bin/env bash
# Check every cache shard, then compare sampled windows against the Foundation model.
set -euo pipefail
policy_dir="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$(cd "$policy_dir/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "$policy_dir/.venv/bin/python" -m sharpa_policy_zoo.openwam.test.test_preprocess \
  --cache-dir "${CACHE_DIR:?Set CACHE_DIR to your own cache}" \
  --weights-dir "${WEIGHTS_DIR:?Set WEIGHTS_DIR to the read-only Foundation assets}" "$@"
