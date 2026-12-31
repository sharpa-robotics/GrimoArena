# RUA on D01

## Reproduce the evaluation

By default, inference pauses simulation. Each episode requires cumulative model
request time plus simulated time to stay strictly below 3,600 seconds. See the
[Direct-RUA skill](../../skills/user/evaluate-d01-rua/SKILL.md) for the evaluation workflow.

Run from the checkout root on one GPU host. The entry point uses the Arena
`grimo24_v1` setting, `mobile_stereo` by default, conditions A–C and 30 Hz control. Each
layout starts a new Arena process, policy, and model conversation. Layout indices 0–49 share the same seeds
across all conditions. Online model responses can vary across runs.

`--num-envs N` (alias `--num_envs`, default 1) runs up to N independent Arena
processes on the selected GPU. Each process has its own policy server, model
conversation, output directory and per-episode budget. With a local client each
process can request inference concurrently. With `--stdio`, the single external
client exchanges one request and reply at a time with separate slot contexts.
Higher concurrency uses more GPU memory and may change model latency. Keep
`--num-envs 1` to reproduce the reference timing. Overlapping episode wall times
must not be added to estimate GPU hours.

RUA, RAX and ASPIRE use the packaged D01 reset pose by default. To select another
pose, pass the same `--robot-config PATH` (alias `--robot_config`) to all three.
With a separate client this path must exist on the evaluation host.

### Setup

1. Prepare the [Arena runtime](../../skills/user/setup-arena/SKILL.md) and
   Grimo assets. Arena's `.venv` has all packages that the launcher needs, so
   the commands below use it. Run them from the repository root.
2. Put Codex CLI 0.177.1 or newer on PATH and sign in with a ChatGPT account.
   Use an isolated Codex home with no extra tools. Set `RUA_ACCOUNT` to
   the active ChatGPT email or its local part. The launcher verifies identity
   before running. Defaults are `--model gpt-6.3-astra --effort xhigh`.

```sh
export CUDA_VISIBLE_DEVICES=0
export ARENA_PYTHON="$PWD/.venv/bin/python"
export RUA_ACCOUNT=your_account
```

### Commands

As in Grimo IL evaluation, omitting `--tasks` selects all 24 tasks and omitting
`--conditions` selects A, B and C. Each task and condition defaults to
50 layouts. The full plan has **3,600 episodes**. Use comma-separated
task and condition lists for subsets. For a short run of 72 episodes (24 tasks x 3
layouts), select `--conditions A --layouts 3`.

- A keeps the recorded scene. `--layouts N` selects the first N layouts.
- B varies lighting and C changes the HDR, floor and surface appearance. Use `--layouts N` for any prefix of 1–50 layouts. The
  launcher generates whole Grimo variants and executes only the requested layouts.
- For one specific layout per task and condition, use `--layout-index K`
  (zero-based) instead of `--layouts`. The launcher derives the complete
  variant and runs only layout K with its original seed and per-layout inputs.
- Use a Python environment with USD bindings (`pxr`) for C, which also requires
  the Grimo HDR and floor texture directories, even for a dry run. They are in the `evaluation/` folder of
  [GrimoArena-assets](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena-assets); the skill has the download command. Supply paths
  on the evaluation host with the same `--hdr_dir` and `--floor_dir` flags as IL.
- This is the public setting. The GrimoArena leaderboard uses unpublished layouts,
  lightings, HDRs and floors and a fourth unpublished condition, D (hard), so its scores do not compare with these.

```sh
# Inspect all three conditions for one task, five layouts each, without a GPU or model
.venv/bin/python -m sharpa_policy_zoo.rua.evaluate --tasks T21 --layouts 5 \
  --hdr_dir "$HDR" --floor_dir "$FLOORS" --dry-run --out outputs/rua-plan

# One episode
.venv/bin/python -m sharpa_policy_zoo.rua.evaluate --tasks T01 --conditions A --layouts 1

# Evaluate a subset with the recorded and varied lighting
.venv/bin/python -m sharpa_policy_zoo.rua.evaluate --tasks T01,T02 --conditions A,B --layouts 3 --num-envs 2

# Charge measured decision latency, including the first chunk
.venv/bin/python -m sharpa_policy_zoo.rua.evaluate --tasks T21 --conditions A --layouts 1 --dynamic-latency --out outputs/rua-dynamic

# One A00 per task with fingertip sensing
.venv/bin/python -m sharpa_policy_zoo.rua.evaluate --track mobile_stereo_tactile --conditions A --layouts 1 --out outputs/rua-tactile-a00
```

With `--track mobile_stereo_tactile`, enable the D01 live deform3 sensor
profiles in the Arena runtime. Each motion decision includes ten fingertip
force vectors and a lossless 300×120 PNG with ten 60×60 XYZ deformation maps.
The top row is the left hand and the bottom row is the right hand, ordered
thumb to little finger. The model receives the tile labels and decoding scale.
Missing sensor data fails validation.
Both tracks use identical camera and action interfaces.

Each invocation requires a fresh output directory (default
`outputs/rua/<timestamp>`). The launcher saves `runs.json`, generated scenes
and `plan.yaml`. The plan uses port 0 as a placeholder. Each run's
`experiment.yaml` records the actual loopback port, the latency mode and the trajectory
recording options. Each model turn is bounded by the remaining joint budget in the default mode.
There is no separate per-turn limit. Connection and session setup still have safeguards. Arena owns simulation time,
termination and scoring. The launcher writes `episodes.json` after each valid
episode and Arena's `summary.json` and `report.md` at the end. Each episode
includes elapsed wall time in seconds, model attempts, request timeouts and connection errors. Task timeouts are Arena
outcomes. A failed process or missing score stops execution and preserves the
run directory for diagnosis. Use a new directory for a retry.

Look under `media/T01/A/000.mp4` for the first T01 replay and under
`T01_A_l00/` for `arena.log`, `results/`, `episode.json`, `turns.jsonl`
and `turns.jsonl.requests.jsonl`. Store these logs privately.

### Codex on a separate host

The Policy Zoo registers `rua` as an experimental Agent with the shared
`agent_program` environment. Its `serve` command uses `RUA_ACCOUNT` and a
fresh run directory for the client logs. When Codex is signed in on a machine
other than the GPU host, run this on the machine with Codex.
Replace the SSH alias, checkout and environment paths. The GPU host needs
the same revision and Arena runtime as above.

```sh
python -m sharpa_policy_zoo.rua.client --account "$RUA_ACCOUNT" --log turns.jsonl \
  ssh GPU_HOST 'cd CHECKOUT && source POLICY_ENV && python -u -m sharpa_policy_zoo.rua.evaluate --stdio --tasks T21 --conditions A --layouts 1 --track mobile_stereo --out outputs/t21'
```

With `--stdio`, the client owns the model, effort, credentials and timing
logs. Pass model options to `rua.client`. The GPU host writes scores, videos
and wall times. Count request attempts and timeouts from the client trace.
Use a new log filename for each invocation and reserve stdout for JSON.

Model requests use a fresh ephemeral conversation after reset. On a timeout
or lost connection the client starts a new conversation with the current
observations and up to 16 previous action frames. Retries share a logical
request ID. Only a completed structured reply can dispatch an action.

## Unpaused evaluation

The simulation pauses during model calls by default. To keep it running, pass
`--dynamic-latency` (alias `--realtime`) on the evaluation host. This mode uses a 3,600-second simulation limit (108,000 control steps at 30 Hz), independent of wall time. Only generated
RUA scenes change. The report also shows success by the original task deadline,
by 3 times the longest recording (`Unpaused Task Limit`, the limit of the other
methods in an unpaused evaluation) and by 5, 10, 30 and 60 simulated minutes. See `within_budget` in each episode
and `success_by_budget` in `summary.json`.

Arena measures each observation upload and complete response, including
encoding, transport, retries and inference. After the synchronous response it
executes one hold per elapsed control tick, rounding up at 30 Hz, then plays
the entire chunk in order. A first hold uses the measured start pose. Later
holds keep the last joint targets. All holds stop the base. The next request
starts after playback. The Arena log records observation step, measured seconds,
hold count and chunk length per decision. Client turn times exclude the Arena
transport and are diagnostic only. Use the same checkout on both hosts.

## Policy boundary

RUA receives the task instruction, measured state, all public RGB camera
views and relative stereo calibration. The tactile track adds the raw force
readings and deformation maps. The model returns a single JSON object with one
field, `actions`, containing 1–20 consecutive native frames at 30 Hz.
The array length determines the duration. Every frame supplies all 69 numbers
in the joint order given by `parts`:

- `left_arm_joint_state` and `right_arm_joint_state` each have 7 positions.
- `left_ee_joint_state` and `right_ee_joint_state` each have 22 positions.
- `torso_joint_state` has 8 positions. All positions are absolute radians.
- `base_velocity` has forward and left velocities in m/s and yaw rate in rad/s.

The model explicitly writes each hold and each zero velocity. The policy checks
the entire chunk before queuing it, converts to the protocol's float32 format
and returns the complete chunk for dynamic evaluation or one frame per tick
for the default evaluation. It never interpolates, fills missing
parts or repeats the last frame. A malformed frame invalidates the whole chunk.
A reset discards any remaining frames. A new decision uses the latest observation.

The policy exposes no tools. RUA does not start SAM3, load
FastStereo weights or request simulator depth. Tool replies and unexpected
model tool events abort the decision. Use the same protocol version on both hosts.
The private client trace records actions and numeric observations without images.

## Request timing

The sibling `<log>.requests.jsonl` records each attempt, including failures.
The action log records one complete `actions` array per successful decision. Join on
`request_id`. UTC instants accompany monotonic durations since sending the turn.
`ack_s` measures local RPC acknowledgment. `first_response_s` measures the first
visible reasoning or answer delta. `first_text_s` measures the first answer
delta. When deltas are unavailable the final message supplies an upper bound.
`complete_s` measures turn completion. These client observations include
transport, queuing and inference. They cannot isolate network time or GPU time.
The outer `seconds` includes cold starts and retries. Use the same account
and model for comparisons. Do not count failed attempts as additional actions.

## Default paused evaluation with a joint budget

Use the same checkout for the model client, policy server and Arena runner.

```sh
.venv/bin/python -m sharpa_policy_zoo.rua.evaluate --conditions A --layouts 3 --out outputs/rua-paused
.venv/bin/python -m sharpa_policy_zoo.rua.evaluate --tasks T21 --conditions A --layout-index 1 --out outputs/rua-paused-T21-A01
```

Each layout has its own 3,600 s budget. While Arena waits for a complete action
chunk, its control clock stops. Charge all model turns, including the first turn
and inference retries, from sending the turn through the reply. Session setup,
image encoding, simulator initialization and the wall time of stepping are excluded.
There is no independent model timeout. A turn still pending when the remaining
budget expires is cancelled and logged as `budget_exhausted`.

Only execute a tick if model seconds plus the resulting simulated time is strictly
below 3,600 s. At the boundary, stop without a hold or a partial tick. An unfinished
episode counts as a timeout. The trace retains the complete predicted chunk even
if only its prefix ran. Read `steps`, `simulation_seconds`, `model_seconds`,
`budget_seconds` and `budget_exhausted` in episodes.json. The Task Limit and
5/10/30/60 minute columns still use simulation time for successful episodes.

`--paused-budget` names this default explicitly. It is mutually exclusive with
`--dynamic-latency`. Layout indices 0, 1 and 2 select seeds
950000, 950001 and 950002 respectively. Use `--dry-run` to inspect the plan.
