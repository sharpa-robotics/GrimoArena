#!/usr/bin/env bash
# Build a D01 OpenWAM feature cache with the policy's uv environment.
set -euo pipefail
policy_dir="$(cd "$(dirname "$0")/.." && pwd)"
arena_root="$(cd "$policy_dir/../.." && pwd)"
export PYTHONPATH="$arena_root${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

defaults=()
[[ -z "${WEIGHTS_DIR:-}" ]] || defaults+=(--weights-dir "$WEIGHTS_DIR")
[[ -z "${CACHE_DIR:-}" ]] || defaults+=(--cache-dir "$CACHE_DIR")

exec "$policy_dir/.venv/bin/python" -m sharpa_policy_zoo.openwam.preprocess "${defaults[@]}" "$@"
