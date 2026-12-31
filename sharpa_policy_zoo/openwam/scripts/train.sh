#!/usr/bin/env bash
# Launch D01 OpenWAM with the policy's uv environment.
set -euo pipefail
policy_dir="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$(cd "$policy_dir/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
python="$policy_dir/.venv/bin/python"
nnodes="${NNODES:-1}"
nproc="${NPROC_PER_NODE:-8}"
world_size=$((nnodes * nproc))
save_dir="${SAVE_DIR:-}"
cache_dir="${CACHE_DIR:-}"
weights_dir="${WEIGHTS_DIR:-}"

# On resume, train.py reads the original cache and weight paths from the run.
inputs=()
[[ -z "$cache_dir" ]] || inputs+=(--cache-dir "$cache_dir")
[[ -z "$weights_dir" ]] || inputs+=(--weights-dir "$weights_dir")
for arg in "$@"; do
    if [[ "$arg" == --resume ]]; then
        inputs=()
        break
    fi
done
[[ -z "$save_dir" ]] || inputs+=(--run-dir "$save_dir")
if (( nnodes == 1 )); then
    launch=(--standalone)
else
    : "${NODE_RANK:?Set the node index starting at zero}"
    : "${MASTER_ADDR:?Set the reachable address of node zero}"
    launch=(--node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29500}")
fi
exec "$python" -m torch.distributed.run --nnodes="$nnodes" --nproc-per-node="$nproc" "${launch[@]}" \
    --module sharpa_policy_zoo.openwam.train "${inputs[@]}" "$@"
