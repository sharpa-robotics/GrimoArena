#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Evaluate one checkpoint of a sharpa_bench run under an evaluation setting and store it as sharpa.eval.v1:
#   <EVALS_DIR>/<policy>/<run_id>/<setting>_step<step>_<variant>/{eval.json, episodes.json, summary.json, report.md,
#   media/<task>/<condition>/<layout>.mp4 and .jpg, raw/}
# Each GPU runs its own PolicyServer and Arena experiment; Runs go longest first to the least loaded GPU.
#
# Usage: bash projects/grimo/evaluation/eval_checkpoint.sh <run_dir> <step> <variant> <gpus, e.g. 0,1,2,3> [tasks, e.g. T01,T21]
#   <variant> names the inference parameters, e.g. h50 with SERVER_ARGS="--exec_horizon 50". The simulation pauses while
#   the policy infers; INFERENCE_LATENCY_S keeps it running, raises the time limits from 1.5 to 3 times the longest
#   recording and adds "_live3x" to the variant. Selecting only some tasks, CONDITIONS or LAYOUTS adds them too, e.g.
#   "_T01-T21_A_layouts5", so that a partial evaluation never takes the place of the full one.
# The servers listen on ports 8100 + GPU index, which must be free. Ctrl-C stops the servers and runners of this script.
# Environment:
#   SERVER_ARGS    extra PolicyServer arguments, also recorded as eval.json policy_args
#   INFERENCE_LATENCY_S simulated seconds each inference takes, during which the robot holds its last targets, or "auto"
#                  for the policy's value in inference_latency.yaml (default 0: the simulation pauses)
#   SETTING        evaluation setting name or YAML path (default grimo24_v1); CONDITIONS limits its conditions, e.g. A
#   LAYOUTS        evaluate only the setting's first layouts; NUM_ENVS caps condition-A layouts per Run (default 10)
#   EVALS_DIR      output root (default <SHARPA_BENCH_ROOT>/evals); point trials at <SHARPA_BENCH_ROOT>/scratch/evals
#   RERUN=1        rerun the Runs with invalid episodes (raw/exp_rerun.yaml) into the same evaluation
#   ALLOW_DIRTY=1  mark the evaluation complete although the Arena checkout has uncommitted changes (trials only)
#   SOURCE         code the PolicyServer imports (default: the run's source snapshot)
#   RUNNER_TIMEOUT caps each GPU's Arena runner in seconds (default 24 h)
#   PREFETCH_STREAMS parallel reads per weight file before the PolicyServers start (default 8)
set -u
# Read each weight file under a checkpoint once in parallel byte ranges, filling the page cache so every PolicyServer
# loads from memory; on an object-store mount such as ossfs one reader per server is over 10x slower.
prefetch() {
  local streams=${PREFETCH_STREAMS:-8} block=$((16 * 1024 * 1024)) start file size count i
  start=$(date +%s)
  while IFS= read -r -d '' file; do
    size=$(stat -c %s "$file")
    count=$(( (size + streams * block - 1) / (streams * block) ))
    for i in $(seq 0 $((streams - 1))); do
      dd if="$file" of=/dev/null bs=$block skip=$((i * count)) count=$count status=none &
    done
    wait
  done < <(find "$1" -type f -size +100M ! -name 'train_state*' ! -name '*_raw.*' ! -name 'optimizer*' -print0)
  echo "$(date -u +%FT%TZ) prefetched $1 in $(( $(date +%s) - start )) s"
}
pids=()
# Background jobs of a script ignore Ctrl-C, so pass it on; each GPU's subshell then stops its server and runner.
stop_all() {
  trap - INT TERM HUP
  echo "$(date -u +%FT%TZ) interrupted, stopping the servers and runners"
  [ ${#pids[@]} -gt 0 ] && kill "${pids[@]}" 2>/dev/null
  wait
  exit 130
}
main() {
  local RUN STEP=$2 VARIANT=$3 GPUS=$4 TASKS=${5:-}
  RUN=$(cd "$1" && pwd) || exit 1
  # SETTING is assigned in its declaration: a bare `local SETTING` would hide the caller's SETTING.
  local ARENA ROOT EVALS SRC SETTING=${SETTING:-grimo24_v1}
  ARENA=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
  # Same default as sharpa_bench.launch. Absolute, because the commands below run in other directories.
  ROOT=$(realpath -m "${SHARPA_BENCH_ROOT:-$HOME/sharpa_bench}")
  EVALS=$(realpath -m "${EVALS_DIR:-$ROOT/evals}")
  SRC=$(realpath -m "${SOURCE:-$RUN/source}")
  local PY=$ARENA/.venv/bin/python
  [ -x "$PY" ] || { echo "No $PY; set up Arena in this checkout first"; exit 1; }
  # A server that an earlier evaluation left behind would answer in place of this checkpoint's.
  local gpu
  for gpu in ${GPUS//,/ }; do
    if (echo > "/dev/tcp/127.0.0.1/$((8100 + gpu))") 2>/dev/null; then
      echo "Port $((8100 + gpu)) of GPU $gpu is in use, perhaps by the server of an earlier evaluation; stop it first"
      exit 1
    fi
  done
  [ -f "$RUN/run.json" ] || { echo "No $RUN/run.json; this script needs a run of sharpa_bench.launch"; exit 1; }
  local POLICY TRACK ENV_DIR UPSTREAM DATA_ROOT
  {
    read -r POLICY && read -r TRACK && read -r ENV_DIR && read -r UPSTREAM && read -r DATA_ROOT
  } < <("$PY" -c "
import json, sys
run = json.load(open(sys.argv[1]))
print(run['policy'], run['track'], run['env_dir'], run['upstream'] or '-', run['data_root'], sep='\n')" "$RUN/run.json") ||
    { echo "Cannot read $RUN/run.json"; exit 1; }
  # PolicyServer module and checkpoint arguments, as in sharpa_policy_zoo/registry.yaml.
  # Policies save either train/checkpoints/<step> or train/checkpoint-<step>.
  local MODULE=$POLICY CHECKPOINT=$RUN/train/checkpoints/$STEP
  [ -d "$CHECKPOINT" ] || CHECKPOINT=$RUN/train/checkpoint-$STEP
  local CHECKPOINT_ARGS=(--run_dir "$RUN/train" --step "$STEP")
  if [ "$POLICY" = gr00t_n1_7 ]; then
    MODULE=gr00t_n17
    CHECKPOINT_ARGS=(--checkpoint_dir "$CHECKPOINT" --track "$TRACK")
  fi
  [ -d "$CHECKPOINT" ] || { echo "No checkpoint $CHECKPOINT"; exit 1; }
  local LATENCY=${INFERENCE_LATENCY_S:-0}
  if [ "$LATENCY" = auto ]; then
    LATENCY=$(cd "$ARENA" && "$PY" -m projects.grimo.evaluation.inference_latency "$POLICY") || exit 1
  fi
  # Results with a running simulation get their own directory beside those with a paused one.
  if "$PY" -c "import sys; sys.exit(not float('$LATENCY') > 0)"; then VARIANT=${VARIANT}_live3x; fi
  case $SETTING in *.yaml) SETTING=$(realpath "$SETTING") ;; esac
  local SCOPE
  SCOPE=$(cd "$ARENA" && "$PY" -m projects.grimo.evaluation.eval_store scope --setting "$SETTING" --tasks "$TASKS" \
    --conditions "${CONDITIONS:-}" ${LAYOUTS:+--layouts "$LAYOUTS"}) || exit 1
  VARIANT=$VARIANT$SCOPE
  local OUT=$EVALS/$POLICY/$(basename "$RUN")/$(basename "$SETTING" .yaml)_step${STEP}_$VARIANT
  local RAW=$OUT/raw
  mkdir -p "$RAW"
  export HF_HOME=$ROOT/pretrained/hf_home HF_HUB_OFFLINE=1 TORCH_HOME=$ROOT/pretrained/torch_home
  [ -d "$ROOT/pretrained/openpi_data" ] && export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$ROOT/pretrained/openpi_data}
  [ "$UPSTREAM" != - ] && export SHARPA_POLICY_UPSTREAM=$UPSTREAM GR00T_SRC=$UPSTREAM
  echo "$(date -u +%FT%TZ) eval $POLICY $TRACK step $STEP $VARIANT, inference latency $LATENCY s, on GPUs $GPUS -> $OUT"

  local EXP=$RAW/exp.yaml RESULTS=$RAW/results
  if [ "${RERUN:-0}" = 1 ]; then
    EXP=$RAW/exp_rerun.yaml
    [ -f "$EXP" ] || { echo "No $EXP: nothing to rerun"; exit 1; }
    RESULTS=$RAW/results_rerun$(date -u +%Y%m%dT%H%M%S)
  else
    local POLICY_ARGS
    POLICY_ARGS=$("$PY" -c "
import json, sys
words = sys.argv[1:]
args = {}
for key, value in zip(words[::2], words[1::2]):
    try:
        value = json.loads(value)
    except ValueError:
        pass
    args[key.lstrip('-')] = value
print(json.dumps(args))" ${SERVER_ARGS:-})
    (cd "$ARENA" && "$PY" -m projects.grimo.evaluation.eval_store start --eval_dir "$OUT" --policy "$POLICY" \
      --run_id "$(basename "$RUN")" --step "$STEP" --checkpoint "$CHECKPOINT" --variant "$VARIANT" \
      --policy_args "$POLICY_ARGS" --track "$TRACK" --setting "$SETTING" --tasks "$TASKS" ${CONDITIONS:+--conditions "$CONDITIONS"} \
      ${LAYOUTS:+--layouts "$LAYOUTS"} --gpus "$GPUS" --inference_latency_s "$LATENCY") || exit 1
    # sharpa_bench.launch keeps a copy of the training manifest in the run and records its session root.
    (cd "$ARENA" && "$PY" -m sharpa_d01.evaluation.ready_pose --manifest "$RUN/manifest.json" --data_root "$DATA_ROOT" \
      --out "$RAW/robot_config_ready.json") || exit 1
    (cd "$ARENA" && "$PY" -m projects.grimo.evaluation.grimo_eval --track "$TRACK" ${TASKS:+--tasks "$TASKS"} --setting "$SETTING" \
      ${CONDITIONS:+--conditions "$CONDITIONS"} --robot_config "$RAW/robot_config_ready.json" \
      --hdr_dir "$ROOT/assets_open/hdr" --floor_dir "$ROOT/assets_open/floors" --num_envs "${NUM_ENVS:-10}" ${LAYOUTS:+--layouts "$LAYOUTS"} \
      --inference_latency_s "$LATENCY" --video_dir "$OUT/media" --out "$EXP") || exit 1
  fi

  # A Run of n environments counts as 1 + 0.25 n single-environment Runs (measured with pi0 on one 4090).
  "$PY" - "$EXP" "$GPUS" <<'EOF' || exit 1
import sys, yaml
from pathlib import Path
experiment, gpus = Path(sys.argv[1]), [int(g) for g in sys.argv[2].split(",")]
config = yaml.safe_load(experiment.read_text())
cost = {name: 1 + 0.25 * run["environment_builder"]["num_envs"] for name, run in config["runs"].items()}
loads = {gpu: 0.0 for gpu in gpus}
assigned = {gpu: [] for gpu in gpus}
for name in sorted(cost, key=lambda n: (-cost[n], n)):
    gpu = min(gpus, key=lambda g: (loads[g], g))
    loads[gpu] += cost[name]
    assigned[gpu].append(name)
for gpu, names in assigned.items():
    runs = {}
    for name in names:
        run = config["runs"][name]
        run["policy"]["port"] = 8100 + gpu
        runs[name] = run
    path = experiment.with_name(f"{experiment.stem}_gpu{gpu}.yaml")
    path.write_text(yaml.safe_dump({"runs": runs}, sort_keys=False, allow_unicode=True))
    print(f"GPU {gpu}: {len(names)} runs, load {loads[gpu]:.1f}")
EOF

  prefetch "$CHECKPOINT"
  trap stop_all INT TERM HUP
  for gpu in ${GPUS//,/ }; do
    local part=${EXP%.yaml}_gpu$gpu.yaml log=$RAW/$(basename "${EXP%.yaml}")_gpu$gpu
    grep -q '^runs: {}' "$part" && continue
    (
      local port=$((8100 + gpu)) server= runner=
      trap 'kill $runner $server 2>/dev/null; wait; exit 143' TERM
      cd "$SRC" || exit 1
      CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$SRC "$ENV_DIR/project/.venv/bin/python" \
        -m "sharpa_policy_zoo.$MODULE.policy_model" "${CHECKPOINT_ARGS[@]}" --port $port \
        ${SERVER_ARGS:-} > "${log}_server.log" 2>&1 &
      server=$!
      local i ready=
      for i in $(seq 180); do
        kill -0 $server 2>/dev/null || { echo "$(date -u +%FT%TZ) GPU $gpu server exited, see ${log}_server.log"; exit 1; }
        (echo > /dev/tcp/127.0.0.1/$port) 2>/dev/null && { ready=1; break; }
        sleep 5
      done
      [ -n "$ready" ] || { echo "$(date -u +%FT%TZ) GPU $gpu server not ready after 900 s"; kill $server; exit 1; }
      cd "$ARENA" || exit 1
      # A failed Run leaves invalid episodes for RERUN=1 instead of ending the GPU's remaining Runs.
      CUDA_VISIBLE_DEVICES=$gpu timeout "${RUNNER_TIMEOUT:-86400}" "$PY" -m sharpa_d01.experiment_runner \
        --experiment_config "$part" --output_dir "${RESULTS}_gpu$gpu" --continue_on_error > "${log}_runner.log" 2>&1 &
      runner=$!
      wait $runner
      echo "$(date -u +%FT%TZ) GPU $gpu runner exit $?"
      kill $server
    ) &
    pids+=($!)
  done
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
  trap - INT TERM HUP

  # Results of later reruns replace earlier ones.
  local results
  results=$(ls -d "$RAW"/results_gpu* "$RAW"/results_rerun* 2>/dev/null)
  [ -n "$results" ] || { echo "No runner results in $RAW; see its *_server.log and *_runner.log"; exit 1; }
  (cd "$ARENA" && "$PY" -m projects.grimo.evaluation.grimo_report --runs "$RAW/exp_runs.json" \
    --results $results --out "$OUT" --experiment "$RAW/exp.yaml") || exit 1
  (cd "$ARENA" && "$PY" -m projects.grimo.evaluation.eval_store finish --eval_dir "$OUT" \
    $([ "${ALLOW_DIRTY:-0}" = 1 ] && echo --allow_dirty)) || exit 1
  echo EVAL_DONE
}

main "$@"
exit
