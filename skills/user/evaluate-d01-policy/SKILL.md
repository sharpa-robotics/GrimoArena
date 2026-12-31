---
name: evaluate-d01-policy
description: Evaluate a D01 policy server (PolicyServer) in closed loop on the Grimo tasks, with the procedure and metrics of the GrimoArena leaderboard and public layouts, lighting and backgrounds. First check the chain with a replay policy on T10. Then write the experiments of setting grimo24_v1 for conditions A, B and C with grimo_eval, run them with sharpa_d01.experiment_runner, and report success rates and stage scores with 95% intervals with grimo_report. Or evaluate one checkpoint completely with eval_checkpoint.sh, which starts the servers and stores the result as sharpa.eval.v1. The simulation pauses during inference by default and can optionally keep running. Use for closed-loop success rates of D01 policies. To train or serve use train-d01-policy, for open-loop 3D comparison visualize-d01-policy-vs-gt, for general Arena experiments run-experiment.
---

# Closed-loop evaluation of a D01 policy

Each Grimo task is one or more Runs of an Arena experiment. In a Run, `BenchRemotePolicy` sends an observation to the
policy server at every control step, receives action chunks and executes them. The observation holds the English
instruction from the scene JSON and the camera images: head 640×480, both wrists 480×480, with the same render settings
as the exported recordings. Tactile tracks also send touch data. Mobile tracks execute base commands through the chassis
controller. An episode succeeds when the scene's success conditions stay true for their hold time. It times out when it
reaches the task time limit. Both end the episode.

- Run all commands from the repository root with Arena's `.venv/bin/python`. The evaluation uses a GPU (`experiment_runner` defaults to `--device cuda:0`). Before you start, check with `nvidia-smi` that the card is idle.
- `<root>` is `SHARPA_BENCH_ROOT`, or `~/sharpa_bench` if it is not set (the same as in sharpa_bench.launch and eval_checkpoint.sh). Condition C needs HDR images and floor textures in `<root>/assets_open/`. They are not in the repository. Download them from [GrimoArena-assets](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena-assets) (about 100 MB):

  ```bash
  uvx hf download Sharpa-Robotics/GrimoArena-assets --repo-type dataset --include "evaluation/*" --local-dir <root>
  ln -s evaluation <root>/assets_open
  ```

- One recorded session is enough for the start pose (step 1) and the dry run (step 2). If no recordings are on disk, download this T10 session of the [public data](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena) (about 150 MB). `$SESSION` below is a session directory:

  ```bash
  uvx hf download Sharpa-Robotics/GrimoArena --repo-type dataset \
    --include "T10_plate_to_rack/2026-11-26_11-10-46-a2f2075a/*" --local-dir <root>/grimo_data
  SESSION=<root>/grimo_data/T10_plate_to_rack/2026-11-26_11-10-46-a2f2075a
  ```

- `$OUT` is the output directory of this evaluation. Do not put it in the repository.

## Inputs

| Item | Description |
|---|---|
| Policy server | `host:port` of a running server. For the released weights see [Released checkpoints](#released-checkpoints), for your own training step 7 of train-d01-policy. A server works for one client at a time: a second client resets it. Note the number of steps the server executes per chunk (such as `--exec_horizon`) |
| Track | `core`, `mobile`, `mobile_tactile`, `mobile_stereo`, `mobile_stereo_tactile`. `grimo_eval --track` must match the track the served policy was trained on |
| Tasks | `--tasks T01,T21`. All 24 by default |
| Setting and conditions | `--setting grimo24_v1 --conditions A,B,C`. Without `--conditions`, all conditions of the setting run, which are these three |
| Number of layouts | 50 per task and condition. `--layouts N` evaluates only the first N |
| Parallel environments | `--num_envs`: the most layouts in one Run of condition A, one environment per layout |
| Start pose | Robot configuration written by `ready_pose`, passed with `--robot_config` |
| HDR images, floors | Needed for condition C: `--hdr_dir <root>/assets_open/hdr`, `--floor_dir <root>/assets_open/floors` |
| Simulation during inference | Paused by default. Add `--inference_latency_s` when the user asks for an unpaused simulation, see the next section |
| Output | The directory of the experiment YAML, the result directory (must be new or empty), the report directory and the video directory |

## Simulation during inference: paused by default, optionally unpaused

Use the paused version when the user does not mention it. Do not ask. Run the unpaused version only when the user asks
for it or wants to measure the cost of inference time.

| | Paused (default) | Unpaused (optional) |
|---|---|---|
| During inference | The simulation stops. Inference time does not count | The simulation runs on. The robot holds its last joint targets (its initial pose during the first inference of an episode) with zero base velocity for ⌈latency × 30⌉ control steps. Then it executes the new action chunk from its beginning |
| Task time limit | 1.5 times the longest training recording | 3 times in total for execution and waiting. The episode also times out when no new stage is completed for 1.5 times the longest recording |
| `grimo_eval` (step 3) | No extra argument | Add `--inference_latency_s <seconds>` |
| `eval_checkpoint.sh` (step 6) | No variable | `INFERENCE_LATENCY_S=auto`, or the seconds. The result directory gets the suffix `_live3x` |

- All limits are rounded up to 10 s. `grimo_eval` writes them into the derived scenes. Do not edit the setting YAML by hand. The leaderboard uses the paused version.
- The latency is a fixed value written into the experiment. It does not depend on the speed of the evaluation machine. The value of each policy is in [inference_latency.yaml](../../../projects/grimo/evaluation/inference_latency.yaml). It is measured with the server alone on one RTX 4090. The command below sends the observations of one environment, and the value is `inference_latency_s.median` in the result. Measure a new policy first, then add its value.

  ```bash
  .venv/bin/python -m sharpa_bench.offline_eval --embodiment sharpa_d01 --manifest <training manifest>.json \
    [--data_root <data directory>] --split train --track <track> --port <port> --max_episodes 1 --max_rows 750 --out <file>
  ```

- If the latency is shorter than one control step (1/30 s, for example ACT), the action is ready within the current control step. Use the result of the paused version directly.
- To run both versions, use one output directory for each and keep the tasks, conditions and layouts the same, so that episodes can be paired. Report the two versions separately. Do not merge them or use one in place of the other.

## Steps

1. **Check the track and the start pose.**
   - A trained policy server accepts only the track of its own run. A different track fails at the handshake. The replay server accepts any track, but the recording must hold the data that the track needs.
   - Tactile tracks (`mobile_tactile`, `mobile_stereo_tactile`): grimo_eval writes `enable_tactile: true` according to the track. The simulated touch uses the packaged `sharpa_d01/tactile/tactile_config.json`. The client sends only the fingertip inputs that the policy declares in the handshake (any of `force`, `deform3`, `gray`). For mobile tracks it writes `chassis_control: true`. The server must be trained on the same track. In a dry run on a tactile track, the replay log also compares the largest |tactile| of the observation and the recording.
   - All recordings start from the same ready pose, which differs from the packaged default reset pose by about 1 rad. The leaderboard uses this pose. Read it from any recorded session:

     ```bash
     .venv/bin/python -m sharpa_d01.evaluation.ready_pose --episodes $SESSION/recording.hdf5 --out $OUT/robot_config_ready.json
     ```

     For your own data, `--manifest <training manifest>.json [--data_root <data directory>]` averages the training sessions that are on disk. The command fails when the first frames of the sessions differ by more than `--tolerance` (default 0.01 rad).

2. **Dry run.** Serve one recording as if it were a policy, to check the chain of server, simulation, cameras and result files:

   ```bash
   .venv/bin/python -m sharpa_policy_zoo.replay.model --episode $SESSION/recording.hdf5 --port 8000
   .venv/bin/python -m projects.grimo.evaluation.grimo_eval --track <track> --tasks T10 --num_episodes 2 --port 8000 \
     --robot_config $OUT/robot_config_ready.json --video_dir $OUT/t10/videos --out $OUT/t10/exp.yaml
   .venv/bin/python -m sharpa_d01.experiment_runner --experiment_config $OUT/t10/exp.yaml --output_dir $OUT/t10/results
   ```

   - Use a T10 session. `--episode` takes the `recording.hdf5` of the public data or of a replay export, or the `<session>.h5` of a Platform session. The replay server ignores the observations and returns the recorded targets in order, `--horizon` (default 10) steps at a time. Every 30 rows it logs the error between the observed and the recorded joint state.
   - Without `--setting`, each task is one Run with one environment. This is only a check of the chain, not the benchmark: most of the room's furniture and objects are missing, the layout uses the scene's own random seed, and the time limit is `task.episode_length_s` in the scene JSON. Never report success rates from it.
   - **Pass criteria:** The runner ends normally. Run `T10` has `status` `completed` in `results/arena_experiment_result.json`. `results/T10/episode_results_rebuild*.jsonl` holds 2 episodes. `videos/T10/` holds `env0_episode000.mp4` and `env0_episode001.mp4`. Replay is open loop and can fail when the layout differs from the recording, so success is not required. `results/index.html` is Arena's page of results per episode. It does not include the videos recorded here.
   - Stop the replay server afterwards, then start the server to evaluate.

3. **Write the experiment.**

   ```bash
   .venv/bin/python -m projects.grimo.evaluation.grimo_eval --track <track> --host <host> --port <port> \
     --setting grimo24_v1 --conditions A,B,C --hdr_dir <root>/assets_open/hdr --floor_dir <root>/assets_open/floors \
     --robot_config $OUT/robot_config_ready.json --num_envs 5 --video_dir $OUT/g24/media --out $OUT/g24/exp.yaml
   ```

   - It writes three things: `exp.yaml`; `exp_runs.json` with the task, condition, layouts, seeds and visual parameters of each Run; and `exp_scenes/` with the derived scenes.
   - [grimo24_v1](../../../projects/grimo/evaluation/eval_settings/grimo24_v1.yaml) evaluates 50 layouts per task and condition, one episode per layout. Layout i uses the placement seed `seed_base` + i under every condition, so results of different conditions can be paired by episode. In the paused version, the time limit of a task is 1.5 times the longest of its 100 training recordings, rounded up to 10 s (50–180 s). The time limits are part of the setting. Results with different limits are not comparable.
   - What each condition changes:

     | Condition | What changes |
     |---|---|
     | A | The scene JSON as it is, with the lighting of the recordings. Only the initial object layout varies with the seed |
     | B | Brightness and color of the ceiling panels. The 10 lightings are listed under `lightings` in the setting |
     | C | The room's walls, ceiling and rug are hidden and replaced by a textured floor and HDR environment light. The surface under the task objects is painted per layout: of every 5 layouts, 2 match the color of one object, 2 are close to its color, and 1 stays as it is. The physics does not change |

     B and C divide the 50 layouts into 10 visual variants (a lighting for B, an HDR image with a floor for C) of 5 layouts each. All tasks use the same variants.
   - The command above is the paused version. For the unpaused version add `--inference_latency_s <seconds>` and use another `--out` and `--video_dir`. The top of `report.md` states which version was used.
   - `--num_envs` sets the most layouts in one Run of condition A. For B and C each Run has one variant and 5 environments.
   - Condition C fails when `--hdr_dir`, `--floor_dir` or a file in them is missing.
   - **Quick trial:** `--layouts N` evaluates only the first N layouts. With condition B or C, N must be a multiple of 5, for example `--layouts 5`.

4. **Run.**

   ```bash
   .venv/bin/python -m sharpa_d01.experiment_runner --experiment_config $OUT/g24/exp.yaml \
     --output_dir $OUT/g24/results --continue_on_error
   ```

   - All Runs execute one after another in one process and share one server. The full A, B and C with `--num_envs 5` are 30 Runs per task, 720 for 24 tasks. To use several GPUs in parallel, use the script in step 6.
   - With `--continue_on_error`, the Runs after a failed Run still execute. The report counts the episodes of the failed Run as invalid.
   - On its first connection, `BenchRemotePolicy` retries for up to 900 s while the server loads its model.
   - An episode ends in one of three ways: success, timeout at the time limit, or a control fault (`d01_control_fault`). An environment that finishes early keeps running extra episodes that are not counted.

5. **Report.**

   ```bash
   .venv/bin/python -m projects.grimo.evaluation.grimo_report --runs $OUT/g24/exp_runs.json \
     --results $OUT/g24/results --out $OUT/g24/report --experiment $OUT/g24/exp.yaml
   ```

   - It writes `report.md`, `summary.json` (with the bounds of the intervals) and `episodes.json` (one row per episode).
   - Episodes are `success`, or `timeout`, `control_fault` or `failure`, which count in the denominator. `invalid` means that the result is missing or has no success verdict. Invalid episodes do not count in any rate.
   - `report.md` has these parts:
     - By condition: number of episodes, number of invalid episodes, SR (success rate, mean over tasks), SR (mean over categories), stage score (mean over tasks)
     - By category: Rearrangement T01–T05, Articulation T06–T08, Assembly T09–T15, Tool Use T16–T19, Whole-Body Coordination T20–T24
     - By task: SR, stage score, failure types, number of invalid episodes, and the median time to success under condition A
     - A stage funnel and a list of invalid episodes

     Rates are written as `SR ± h`, where h is half the width of the 95% interval. A single task uses the Wilson interval. Aggregates use a bootstrap that resamples tasks and then layouts. B and C first resample visual variants.
   - Stage score: a successful episode counts 1. A failed episode gets a share of 0.5 in proportion to the scored stages it completed.
   - **Average of A, B and C:** The mean of the three conditions with equal weights. Report it only when all three are complete. To rank methods, use the average SR first and break ties by the average stage score. The leaderboard average also includes condition D, which is not public, so do not call this value a leaderboard average. grimo_report does not compute this average. Compute it from `conditions.<A|B|C>.task_macro.value` and `conditions.<A|B|C>.score.task_macro.value` in `summary.json`. The interval for the average is the Wilson 95% interval of the pooled successes and valid episodes of the three conditions (`grimo_report.wilson_interval` computes it). The full evaluation is 24 tasks × 50 layouts × 3 conditions = 3600 episodes.
   - When tasks were evaluated separately, with the same conditions and layouts, pass all `exp_runs.json` files to `--runs` and all result directories to `--results`, without `--experiment`.
   - When there are invalid episodes, `--experiment` writes `exp_rerun.yaml` in the same directory, with only the Runs that hold invalid episodes. Run it with experiment_runner into a new result directory. Then pass both the old and the new directory to `--results` and generate the report again. Results in later directories replace those in earlier ones.

6. **Evaluate one checkpoint completely.** For a run trained with sharpa_bench.launch, [eval_checkpoint.sh](../../../projects/grimo/evaluation/eval_checkpoint.sh) does steps 1 and 3–5 in one command and starts a server on each GPU:

   ```bash
   CONDITIONS=A,B,C SERVER_ARGS="--exec_horizon 50" \
     bash projects/grimo/evaluation/eval_checkpoint.sh <run_dir> <step> h50 0,1,2,3 [T01,T21]
   ```

   - The arguments are, in order: the run directory (policy, track, environment and manifest are read from its `run.json`); the checkpoint step; the variant, a short name of the inference parameters that matches `SERVER_ARGS`; the GPU list; and an optional task list.
   - The checkpoint must be the directory `$RUN/train/checkpoints/<step>/` or `$RUN/train/checkpoint-<step>/` (the layouts of pi0, pi05, dm05 and gr00t_n1_7, and of touchwam after export). Otherwise the script exits. It does not take released checkpoints, which have no `run.json`. For these and for other policies, start the server yourself and follow steps 1 and 3–5, see [Released checkpoints](#released-checkpoints).
   - Each GPU runs one server on port 8100 + GPU index. The script exits when such a port is already in use, because an old server would answer in place of this checkpoint. Ctrl-C stops the servers and runners that the script started. Each GPU has its own part of the experiment, `raw/exp_gpu<N>.yaml`. Runs are assigned from longest to shortest, each to the GPU with the least load.
   - The script generates the start pose itself, from `manifest.json` (the copy of the training manifest in the run directory) and the `data_root` in `run.json`. HDR images and floors always come from `<root>/assets_open/`. For the π0 policies, the PaliGemma tokenizer is read from `<root>/pretrained/openpi_data` when that directory exists (`OPENPI_DATA_HOME`).

     | Environment variable | Effect |
     |---|---|
     | `INFERENCE_LATENCY_S` | Default 0, the paused version. With `auto` (the policy's value in `inference_latency.yaml`; the script exits if there is none) or a number of seconds above 0, the unpaused version runs and the variant gets the suffix `_live3x` |
     | `SETTING` | Evaluation setting, default `grimo24_v1` |
     | `CONDITIONS` | By default all conditions of the setting (A, B, C) |
     | `LAYOUTS` | Evaluate only the first N layouts |
     | `NUM_ENVS` | Layouts per Run of condition A, default 10 |
     | `SERVER_ARGS` | Extra server arguments, also recorded as `policy_args` in `eval.json` |
     | `EVALS_DIR` | Output root, default `<root>/evals`. Put trials in `<root>/scratch/evals` |
     | `RERUN=1` | Rerun the Runs with invalid episodes from `raw/exp_rerun.yaml` into the same evaluation directory |
     | `ALLOW_DIRTY=1` | Mark the evaluation complete although the Arena checkout has uncommitted changes. For trials only |

   - The output layout is sharpa.eval.v1:

     ```text
     <EVALS_DIR>/<policy>/<run_id>/<setting>_step<step>_<variant>[_<part>]/
       eval.json  episodes.json  summary.json  report.md
       media/<task>/<condition>/<layout>.mp4 and .jpg
       raw/  exp.yaml  exp_runs.json  exp_gpu<N>.yaml  results_gpu<N>/  exp_gpu<N>_server.log  exp_gpu<N>_runner.log
     ```

   - An evaluation of only some tasks, conditions or layouts gets a directory of its own with the part in its name, such as `_T01-T21_A_layouts5`. `eval.json` lists its `tasks`, `conditions` and `layouts`, and `full_setting` is `false`.
   - The script prints `EVAL_DONE` at the end. `status` in `eval.json` becomes `complete` when there are no invalid episodes and the tracked files of the Arena checkout have no uncommitted changes (or `ALLOW_DIRTY=1` is set). One line is then appended to `<EVALS_DIR>/index.jsonl`. A complete directory cannot be written to again. With invalid episodes the status stays `running`. Run again with the same arguments and `RERUN=1`.
   - `eval.json` records the setting fingerprint, a hash of the setting YAML and the 24 task scenes. Two evaluations are comparable only when their fingerprints are equal and both are paused or both are unpaused. An `inference_latency_s` of 0, or none, means the paused version.
   - A complete evaluation takes a long time. Run it in the background and save its output. When something fails, read the server and runner logs in `raw/`.

## Released checkpoints

The weights of the 14 leaderboard policies are on
[Hugging Face](https://huggingface.co/Sharpa-Robotics/GrimoArena-checkpoints), one folder per policy. Evaluate one like this:

1. **Environment.** `launch env` builds it once and prints its directory. `$ENV_PY` is `project/.venv/bin/python` in that directory. Phoenix-MWA and FTP-1 do not use the launcher: see [phoenix_d01/README.md](../../../sharpa_policy_zoo/phoenix_d01/README.md) and [ftp1/README.md](../../../sharpa_policy_zoo/ftp1/README.md).

   ```bash
   .venv/bin/python -m sharpa_bench.launch env pi05
   ```

2. **Weights.** Download only the folder of the policy. The page lists the folders and, for each policy, the pretrained weights that it needs in addition.

   ```bash
   uvx hf download Sharpa-Robotics/GrimoArena-checkpoints --include "pi05/*" --local-dir <root>/released
   ```

3. **Server.** The commands for all policies are in "Serve the released checkpoints" in section 4 of [sharpa_policy_zoo/README.md](../../../sharpa_policy_zoo/README.md). For π0.5:

   ```bash
   PYTHONPATH=. $ENV_PY -m sharpa_policy_zoo.pi05.policy_model --run_dir <root>/released/pi05 --port 8000
   ```

   - The default arguments of the servers are those of the leaderboard results. Only FastWAM needs `--execute-steps 24`.
   - The checkpoints have no training step, so do not pass `--step`.

4. **Evaluate.** Follow steps 1–5 with `--track mobile`, or `--track mobile_tactile` for TouchWAM and FTP-1.

**ACT and DP** have one model per task (`act/T01` … `act/T24`, `dp/T01` … `dp/T24`). A server knows only its own task, so
evaluate task by task, then write one report. For ACT, after `launch env act`, the download of `act/*` and step 1:

```bash
for T in $(seq -f 'T%02g' 1 24); do
  mkdir -p $OUT/$T
  PYTHONPATH=. $ENV_PY -m sharpa_policy_zoo.act.policy_model --run_dir <root>/released/act/$T --port 8000 \
    > $OUT/$T/server.log 2>&1 &
  SERVER=$!
  .venv/bin/python -m projects.grimo.evaluation.grimo_eval --track mobile --tasks $T --port 8000 \
    --setting grimo24_v1 --conditions A,B,C --hdr_dir <root>/assets_open/hdr --floor_dir <root>/assets_open/floors \
    --robot_config $OUT/robot_config_ready.json --num_envs 5 --video_dir $OUT/media --out $OUT/$T/exp.yaml
  .venv/bin/python -m sharpa_d01.experiment_runner --experiment_config $OUT/$T/exp.yaml \
    --output_dir $OUT/$T/results --continue_on_error
  kill $SERVER; wait $SERVER
done
.venv/bin/python -m projects.grimo.evaluation.grimo_report --runs $OUT/T*/exp_runs.json \
  --results $OUT/T*/results --out $OUT/report
```

## Delivery

Report to the user:

- Policy: name, run directory, released folder or server address, checkpoint step, inference parameters (executed steps or variant)
- Paused or unpaused. For the unpaused version state the inference latency. If a paused result on the same layouts exists, list it too and give the difference in success rate
- Track, evaluation setting (with the setting fingerprint for eval_checkpoint.sh results) and conditions
- Number of layouts × number of tasks (such as 50 × 24), whether only the first N layouts were evaluated, and the number of invalid episodes
- SR ± half the 95% interval for each condition (mean over tasks), and the average of A, B and C with its interval
- Stage score for each condition (mean over tasks), and the average of A, B and C
- Absolute paths of `report.md`, `summary.json` and the video directory. With eval_checkpoint.sh, give the evaluation directory and the `status` in `eval.json`
- Whether the dry run passed, and whether the servers you started have been stopped

Also state that this is a result on the public evaluation setting. The leaderboard's layouts, the lighting of B, the
HDR images and floors of C and its fourth condition, D (hard), are not public, so the two scores cannot be compared
directly. If only some layouts, tasks or
conditions were evaluated, say so.
