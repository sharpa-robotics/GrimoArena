# Arena agent programs

This package runs frozen programs against Arena and coordinates development and evaluation. Native exploration and policy entry points live in `sharpa_policy_zoo/rax` and `sharpa_policy_zoo/aspire`.

RAX and ASPIRE deliver frozen Python programs as policies. Arena owns resets, observations, simulation steps, termination and scoring. The native exploration runs on development data. Its selected program enters the same websocket evaluator as a learned policy.

Development rollouts and frozen evaluations save Arena state trajectories in each run's `results/<run>/dataset_*_rebuild*.hdf5`. Within each demo, `initial_state` and `states` hold the simulated scene, and `actions` and `processed_actions` hold the applied control sequence. Match `episode_id/env_id` and `episode_id/episode_in_env` to the adjacent episode JSONL in the same rebuild. Keep the experiment YAML, scene configuration and `d01_execution.json` alongside the data. An orderly stop exports the available prefix with `trajectory_incomplete` set. Only Arena's episode-result rows contribute scores. A hard process or machine failure can lose an open episode. No additional camera is enabled for trajectory capture.

On the execution host, use an Arena checkout with its simulator in `.venv`. Build the CPU policy runtime with `.venv/bin/python -m sharpa_bench.launch env rax` or `env aspire`. Both use the same environment definition and pin the two upstream revisions. The runtime requires Linux bubblewrap with user namespace support. Set `--remote-env` to the resulting environment’s `project` directory. For an independently provisioned run root, the alternative layout is `method-env/bin/python` and `upstream/{rax,aspire}`.

## Explore and freeze

Run from the Arena repository on the model machine, which is signed in to Codex. Set the variables below to
absolute paths on the execution host. Use a unique run ID. Both methods require the
model machine to reach the execution host over non-interactive SSH.

```bash
.venv/bin/python -m sharpa_bench.launch explore rax --task T21 --track mobile_stereo \
  --execution-host "$GPU_HOST" --remote-arena "$ARENA" --remote-env "$PROJECT" \
  --remote-root "$RUN_ROOT" --version example --run-id rax-t21-01 \
  --budget-hours 6 --accounted-budget --token-source "$ACCOUNT" --model "$MODEL" \
  --rounds 200 --explore-only
```

For ASPIRE change the method and ID and use `--rounds 8 --generations 5 --parallel-per-gpu 4`.
The account is the signed-in Codex email or username. Use `--model-host HOST` to run
Codex on a separate signed-in machine and `--auth device` for device login when needed.
Keep credentials on the model machine. With `--accounted-budget`, add model-active time
and simulated seconds across lanes. Omitting this flag uses elapsed wall time.

The execution host writes `experiments/<version>/<run-id>/` under the run root.
Keep `selection.json` and the artifact directory it identifies. Repeat the same versioned
command with `--resume` after an interruption. Verify the previous owner and child processes
are gone before clearing a stale claim. A terminal outcome remains terminal.

Each RAX and ASPIRE development episode uses the task's simulation time limit
from `grimo24_v1`, including interactive trials, rehearsals, Fix Loop and EvoSearch.
At 30 Hz, T21 allows 70 simulated seconds (2,100 steps). Development layouts
remain separate from formal layouts. The exploration budget applies across episodes.

### RAX

The pinned `harness.codex_cli.auto_research.run_agent` drives the research conversation. RAX's `ResearchFrontend` and `Supervisor` own `start_episode`, `evaluate`, `finish`, registration and submission. In an interactive episode the researcher inspects the head camera, reads robot state, and applies bounded actions before writing a controller. Arena pauses at the next action request. Its completed episode record supplies the verdict; closing a development episode early records the step count and an unscored close.

The agent registers its single-file controller and rehearses it on a fresh Arena development layout. Both kinds of episodes consume the same `--rounds` budget and exploration allowance. Development seeds exclude the formal schedule. Native recordings and manifests live under `research/`; `interactive-*/` records the manual trials and `rehearsal-*/artifact` contains the snapshotted program. After native submission the Arena evaluator verifies the selected digest and serves the program through the regular policy protocol.

### ASPIRE

During the Fix Loop, use `run_seed` with a `probe_*` version for short inspections. Assign public measurements to `result` and print diagnostics. The program may exit without sending another action. A completed probe returns `ok`, the current head image, a JSON result (up to 32 KiB), the first 8,192 stdout characters and up to 32 recent public call summaries. Large arrays are summarized by shape and dtype. Each seed stores `source/program-result.json` and `logs/program.stdout`. A program error retains the diagnostic output. Completing a probe does not establish task success or qualify a version for selection. Numbered candidates and frozen policies must continue acting until Arena ends the episode.

The EvoSearch worker prompt and the pinned `.claude/skills/evosearch/scripts/evosearch_eval.py` drive the budgeted search. `--generations` allows one to five generations. Later mutations receive the previous generation’s top three programs, development results and mutation notes. Search stops at an 80% development pass rate or the generation limit. The selected program undergoes the provenance audit at handoff. For a versioned wall-clock run, an expired budget or rejected handoff closes exploration. The coordinator preserves the original audit and considers successful, previously executed development programs on seeds 51–65. It ranks by verified successes, then by valid trials, and prefers the audited Fix Loop baseline on ties. A quarantine excludes that digest. A different program requires provenance approval or a matching accepted Fix Loop PASS. The cutoff review can finish after the deadline and cannot mutate programs or run extra development episodes. Its ranking and review are archived under `deadline-selection/`. Candidate A copies a development baseline and the worker proposes alternative programs from development feedback. Pass `--baseline-trial /absolute/dev/trial` to use a recorded baseline with a verified digest. Without this option the iterative-debugging guide is used to propose and test an initial program. New ASPIRE runs use four concurrent seed trials per GPU (override with `--parallel-per-gpu`). Resuming an older run retains its original width. The evaluator discovers candidates, runs Arena development seeds 51–65 for each via its `--cap-harness` extension, reads execution receipts, and produces `iter_00/iter_summary.json`. The upstream leaderboard ranks by pass rate then program errors. A valid baseline wins a tie in pass rate in accordance with the worker's handoff rule. `--rounds` sets the population size (2 to 8). If no candidate passes, ASPIRE records `BLOCKED` and the normal handoff ends. The Fix Loop worker can probe, write versions, and inspect real development outcomes. Its selected fix is checked once on seeds 66–80. Formal evaluation uses only the frozen selection in Arena grimo24_v1, after exploration closes.

## Evaluate an existing program

The leaderboard programs are in the `programs/` folder of [GrimoArena-assets](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena-assets). Their `MANIFEST.json` lists the
SHA-256 of each program:

```bash
uvx hf download Sharpa-Robotics/GrimoArena-assets --repo-type dataset --include "programs/*" --local-dir "$DOWNLOADS"
```

The HDR and floor textures of condition C are in the `evaluation/` folder of the same dataset (`--include "evaluation/*"`).
Set `HDR` to `$DOWNLOADS/evaluation/hdr` and `FLOORS` to `$DOWNLOADS/evaluation/floors`.

Transfer the whole selected artifact directory and verify its program digest against
the development handoff. Use the same tool configuration. From the execution host's
Arena checkout, with a fresh output directory, run

```bash
.venv/bin/python -m sharpa_bench.launch evaluate-agent \
  --artifact "$ARTIFACT" --sha256 "$DIGEST" --env-dir "$PROJECT" \
  --hdr-dir "$HDR" --floor-dir "$FLOORS" --out "$OUTPUT"
```

The artifact selects the task, method and track. New evaluations default to all
Grimo24 conditions A/B/C and 50 layouts per condition (150 episodes per task). Select the
first 1–50 layouts per condition with `--layouts`. For example, add
`--conditions A,B --layouts 3 --num-envs 2` to evaluate six episodes in batches
of at most two. Only C requires the HDR and floor directories and
USD bindings. A shortened final variant keeps the original seeds and scene inputs.
This is the public setting. The GrimoArena leaderboard uses unpublished layouts,
lightings, HDRs and floors and a fourth unpublished condition, D (hard), so its scores do not compare with these.

`--num-envs` (alias `--num_envs`) caps environments per Arena run at five by
default. Shared lighting and floor variants may produce smaller batches.
`--robot-config` (alias `--robot_config`) accepts the same D01 reset JSON as
Direct-RUA. Omitting it uses the package pose. Keep the same reset configuration,
conditions, layout count and environment limit when resuming.

Results live under `evaluation/report/` and `outcome.json`. Resume the same command
with `--resume` to reuse completed batches. An Arena timeout counts as unsuccessful.
When a program exits, raises, sends an invalid request or needs more than 90 s for its next action, the robot holds
the program's last joint targets with the base stopped until the episode ends. Arena scores the episode as usual, and
`evaluation/policy.log` names the episode's environment, step and reason. A program that never sends a request points to
a broken runtime, and the evaluation stops with an error.
Keep formal results out of development. To combine exploration and scoring, replace
`--explore-only` in the versioned command with `--hdr-dir "$HDR" --floor-dir "$FLOORS"`.
An unversioned invocation without `--explore-only` is a smoke test on A/000 only.

### Paused and unpaused evaluation of frozen programs

The default evaluation pauses the simulation while waiting for a response. Add
`--dynamic-latency` to `evaluate-agent` to keep it running for the actual decision
time. Use the same flag on resume. Exploration and its probes retain their existing
timing.

Arena times each environment independently from sending its observation
through receiving its target. This includes program startup on the first
decision, communication, computation, and any tools on that path. The first
decision costs its full duration rounded up to ticks. Later targets get one
control period to arrive. Only overruns add holds, with fractional rounding
credit carried within that environment until reset. At 30 Hz, 30 consecutive
2 ms decisions after startup take 30 steps. A 2.3 s decision after a step
adds 68 holds before its action. Arena inserts holds after each synchronous
reply and records the timing in `arena.log`. The program's step counter still
counts submitted actions.

Arena's time limit includes the holds. It rises from 1.5 to 3 times the longest
recording, and an episode also times out after 1.5 times that length without a new
stage. Paused and unpaused results do not compare with each other.

## Method tools

The default Arena track is `mobile`. Its three RGB views come from the left head camera and the two wrists. Stereo depth estimation requires a synchronized left/right image pair, which this track does not publish.

ASPIRE exposes `get_observation()`, `get_robot_state()` and `step(targets)`. RAX exposes the same operations through native `ctx.call` with a `d01_` prefix. Its observation reply carries the complete frame in base64-encoded Arena msgpack. The state reply carries the instruction, control-step index and per-part values. A step consumes one full action frame and returns when Arena supplies the next observation. A reset discards the pending step and restarts that environment’s program.

### Calibrated head stereo

Select `--track mobile_stereo` for RAX or ASPIRE. Actions, proprioception, both wrist RGB views and scoring follow
`mobile`. The camera stream captures the head pair together. The original RGB images are `vision.cam_head.color`
(left) and `vision.cam_head_right.color` (right). `stereo_calibration` contains each eye's 3×3 pixel intrinsics
(`K_left`, `K_right`), OpenCV pinhole distortion vectors (`D_left`, `D_right`, ordered k1, k2, p1, p2, k3),
and the fixed optical transform `p_right = R_right_left @ p_left + t_right_left_m`. Axes are right, down, forward.

ASPIRE calls `faststereo([[u, v], ...])`; RAX calls `ctx.call("d01_faststereo", pixels_xy=[[u, v], ...])`.
Both return `depth_m` in pixel order (left optical Z in metres, null for missing estimates). For third-party
Python policies, `sharpa_bench.agents.faststereo.estimate_depth(left_rgb, right_rgb, calibration)` returns a dense
float32 map on the raw left RGB grid, with NaN for missing pixels. Inference runs on request, using only the image
pair and calibration. World poses, rendered depth and scene geometry are outside this interface.

FastStereo uses CUDA device 0 within the GPU allocation of each task. A missing CUDA execution provider stops inference.
Both the Arena interpreter (interactive RAX) and the agent program interpreter (frozen RAX and ASPIRE) already
include OpenCV. Install ONNX Runtime into a separate directory so neither locked environment changes, and point
`ARENA_FASTSTEREO_PROVIDER` at it in the execution process environment:

```bash
python3 -m pip install --target "$ORT_DIR" onnxruntime-gpu==1.30.0
export ARENA_FASTSTEREO_PROVIDER="$ORT_DIR"
export LD_LIBRARY_PATH="$ARENA/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:$ARENA/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
```

This build needs CUDA 13 and cuDNN 9. The agent program interpreter has no CUDA libraries of its own, so the
`LD_LIBRARY_PATH` line borrows them from the Arena checkout `$ARENA`. Without it ONNX Runtime cannot load
`libcublasLt.so.13` and FastStereo stops. Export the Fast-FoundationStereo
checkpoint with the upstream `scripts/make_single_onnx.py` for a fixed input size. Set `ARENA_FASTSTEREO_ONNX`
in the execution process environment or place the export at `~/.cache/faststereo/fast_foundationstereo.onnx`.
The NVIDIA fixed-resolution 480×736 ONNX export also works (verified SHA-256
`794647dc718c9564d5ccb56d15527b70a9267e8ddfbd5ecb1e784b323fbd60ed`). [NVIDIA model files](https://huggingface.co/nvidia/c-fast-foundationstereo/tree/main/onnx)

Keep any ONNX external tensor files alongside it. [Upstream model and export instructions](https://github.com/NVlabs/Fast-FoundationStereo)

ASPIRE on either stereo track also exposes its native `segment_text(camera_name, text)` tool in development and evaluation.
Start the pinned upstream service on each ASPIRE execution host with its licensed SAM3 weights and CUDA environment:
`python -m cap_harness.providers.sam3.service --device cuda:0 --host 127.0.0.1 --port 8114`.
The service comes from the ASPIRE checkout in the `agent_program` environment (`project/.upstream/aspire`, extra
`providers-sam3`). The weights are Meta's gated `facebook/sam3` repository on Hugging Face: request access on the model
page, then set up the token as that checkout's `docs/host-setup.md` describes.
All lanes on the host share this service. It receives only the selected public RGB image and text prompt.
Check `result.ok` before using `result.segmentations` (mask, box_xyxy, score); an empty match is recoverable.

### RAX and ASPIRE stereo with fingertip observations

Use `explore rax --track mobile_stereo_tactile` or `explore aspire --track mobile_stereo_tactile` with the other flags from the example.
This input-only track adds ten fingertip sensors to `mobile_stereo`. It uses the same
static scenery, 30 Hz joint and base commands, FastStereo and Arena scoring. No
experience file is supplied. ASPIRE includes the ten initial forces in the development observation.
During probes, Fix Loop, EvoSearch and evaluation, `get_robot_state()` returns
`tactile` alongside `state`. Use `get_observation()` for the full frame including
`tactile_deform3`. Only send action targets derived from `state` to `step()`.

Keep tactile deformation enabled. During RAX interaction, `d01_get_robot_state` returns
`tactile[finger]` with six channels (the first three are local forces in N).
`d01_get_observation` adds one lossless PNG after the head pair. Read the tile
order from `tactile_deform3_tiles`. In frozen programs, the decoded frame includes
`tactile` and `tactile_deform3` keyed by finger. Each deformation map is a
60×60×3 uint8 XYZ array. Missing maps fail validation. Evaluation reads the track
from the frozen manifest and enables tactile sensors automatically.

## Optional D01 motion tools

Both launch commands default to **off**, even on a configured GPU host.
For either stereo track, append `--enable-curobo` to `explore` to offer motion tools.
Automatic evaluation inherits this choice. For standalone `evaluate-agent` and
resumes, repeat the same choice. The boolean `curobo` in `artifact.json` records
availability, even if the program never called a tool. A missing or mismatched
field stops evaluation. Keep the original manifest unchanged.

RAX uses `ctx.call("d01_plan_motion", ...)` and other
`d01_` tools. ASPIRE uses registered functions. Both use the same
[arguments and results](motion/__init__.py) in development and evaluation.

1. On the execution machine export from the checkout's D01 robot asset into a fresh directory.
   `.venv/bin/python -m sharpa_bench.agents.motion.export --out /path/to/d01-motion`
   The full URDF is kinematic only. The planner uses `upper.urdf` and `robot.json`.
   Re-export both after changing the robot asset or the fitting code. Torso and arm
   spheres are fitted inside each D01 USD collision hull. These approximations can
   miss shallow contact. Arena still resolves contacts with its own physics model.
2. Prepare a separate GPU interpreter with cuRobo revision
   `8e734f3ced1df898990bcd92de40abce475907db`, NumPy, SciPy and OpenCV.
   Alternatively place the cuRobo package under `backend/` and its extra dependencies
   under `extra/` in the export directory. Only the planning subprocess imports them.
   Do not change Arena's locked dependencies.
3. Set `ARENA_CUROBO_HOME` to the absolute export directory and `ARENA_CUROBO_PYTHON`
   to the absolute GPU interpreter in the execution host's campaign, interactive tool
   and policy environments, including resumed evaluation. The variables locate the runtime only. Keep the FastStereo variables from
   the FastStereo section above.
   Environment variables on the model host alone are not forwarded by SSH.

The target is a hand mount in the current robot base frame, the `north` link (metres, wxyz). FK and IK
use the robot model. Scene checks and planning use the current stereo depth estimate,
fixed head mount calibration and observed joint angles. They cannot see through occlusions.
Collision spheres and visible surface voxels approximate geometry. Only one arm moves per
plan, with no automatic execution or attached object model. Check `ok` and execute each
30 Hz row through ordinary complete joint actions. Replan if other joints or the base move.
