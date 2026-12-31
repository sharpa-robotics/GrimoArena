---
name: train-d01-policy
description: Train a benchmark policy of the model zoo (ACT, DP, pi0, pi0.5, GR00T N1.7, DM0.5, LingBot-VLA, MolmoAct2, FastWAM, TouchWAM, OpenWAM, InternW0-Delta) on recorded D01 sessions with sharpa_bench.launch and make it usable. Covers choosing the policy and track, the dataset manifest and pretrained weights, the environment, the smoke run, training, export, the policy server and an offline error check on recorded sessions. Use to turn recorded data into a policy server that a simulation can connect to, without reading every README of sharpa_policy_zoo. For open-loop 3D comparison use visualize-d01-policy-vs-gt, for closed-loop success rates use evaluate-d01-policy.
---

# Train a D01 policy

`sharpa_bench.launch` builds a separate environment for each policy, trains it and defines its server command, all from
[registry.yaml](../../../sharpa_policy_zoo/registry.yaml). This skill goes through the whole process in order. The
hyperparameters, input and output conventions and measured speeds of each model are in
[sharpa_policy_zoo/README.md](../../../sharpa_policy_zoo/README.md). Look them up when needed.

- Run all commands from the repository root. The launcher uses Arena's `.venv/bin/python`. Policy dependencies go only into the policy's own environment, never into `.venv`.
- `<root>` below is the launcher's working directory: `SHARPA_BENCH_ROOT` if it is set, otherwise `~/sharpa_bench`. For multi-node training it must point to a directory shared by all nodes.
- Do the smoke run, training, weight conversion and export on a GPU training server. Weight conversion and the MolmoAct2 export need more than 32 GB of host memory at their peak. Do not run them on a machine with 32 GB or less. Before you use a GPU, check with `nvidia-smi` that it is idle.

## Inputs

| Item | Description |
|---|---|
| Policy | A name in `registry.yaml`: `act`, `dp`, `pi0`, `pi05`, `gr00t_n1_7`, `dm05`, `lingbot_vla`, `molmoact2`, `fastwam`, `touchwam`, `openwam`, `internw0_delta`. FTP-1 (`ftp1`) and Phoenix-MWA (`phoenix`) have their own scripts and do not use the launcher, see their READMEs |
| Track | `core`, `mobile` or `mobile_tactile`. It must be in the policy's `tracks` |
| Data | Session root with one subdirectory per session, which holds `meta.json` and either `recording.hdf5` (public data, replay export) or `<session name>.h5` (Platform session) |
| Manifest | Path of the `manifest.json` that comes with the public data (the one at the top for all tasks, the one in a task folder for one task), or of a new JSON written with `sharpa_policy_protocol.dataset` |
| Pretrained weights | `<root>/pretrained/<pretrained name in the registry>`, or a path given with `--pretrained`. ACT and DP need none |
| GPUs | `--gpus` per node (default 8 for `train`). Add `--nodes` for several nodes |

## Steps

1. **Choose the policy and track.** List each policy's status, tracks, whether the launcher can train it, and the name of its pretrained weights:

   ```bash
   .venv/bin/python -c "
   import yaml
   for name, entry in yaml.safe_load(open('sharpa_policy_zoo/registry.yaml'))['policies'].items():
       print(name, entry.get('status'), entry.get('tracks'), 'train' in entry, entry.get('pretrained'))
   "
   ```

   - The launcher can train only policies with `status: ready` and a `train` command. `replay` only replays a recording to check the chain. FTP-1 (`ftp1`) and Phoenix-MWA (`phoenix`) have their own scripts, see [ftp1/README.md](../../../sharpa_policy_zoo/ftp1/README.md) and [phoenix_d01/README.md](../../../sharpa_policy_zoo/phoenix_d01/README.md). This skill does not cover them.
   - `registry.yaml` decides which tracks are valid. The launcher checks them.
   - `core` is 66 joints (both arms, both hands, torso and neck) and 3 cameras (head, left wrist, right wrist). `mobile` adds a 3-dimensional base velocity (vx, vy, wz). `mobile_tactile` adds fingertip touch to `mobile`. Each policy chooses the touch input it reads: 60-dimensional fingertip forces and torques, the three-channel deformation map deform3, or grayscale depth maps. Reading fails when a recording has no touch or base data that the track needs.

2. **Manifest.** The manifest records the session root `root`, the instructions and the names of the train and val sessions. All policies share one manifest.

   - `launch train` and `smoke` both require `--manifest` with the path of the JSON file.
   - **Public Grimo data for 24 tasks:** Download it from [Hugging Face](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena) with `uvx hf download Sharpa-Robotics/GrimoArena --repo-type dataset --local-dir <data directory>`. It is 878 GB in total, so check the free disk space first. The data has one folder per task (`T01_return_desk_stationery/<session>/` … `T24_pan_to_stove/<session>/`, 100 sessions per task). Add `--include "T01_*/*"` to get only one task. The manifests come with the data. Their `root` is `.`, and they can be used directly as `--manifest`. The `manifest.json` at the top holds all 2400 sessions, and the `manifest.json` in each task folder holds only the 100 sessions of that task. All of them are training sessions and there are no validation sessions, so offline evaluation needs `--split train` (see step 8). For a smoke run (step 5) the first three sessions of a manifest are enough (100–500 MB each):

     ```bash
     DATA=<data directory>
     uvx hf download Sharpa-Robotics/GrimoArena --repo-type dataset --include "T01_*/manifest.json" --local-dir $DATA
     for S in $(.venv/bin/python -c "import json, sys; print(*json.load(open(sys.argv[1]))['train'][:3])" $DATA/T01_*/manifest.json); do
       uvx hf download Sharpa-Robotics/GrimoArena --repo-type dataset --include "T01_*/$S/*" --local-dir $DATA
     done
     ```

     In the names of scripts and configurations, `grimo24_kd20` stands for this dataset. `sharpa_bench/train_grimo24_kd20.sh` needs a manifest directory. This command writes `joint.json` and `T01.json` … `T24.json` with the same content as the manifests that come with the data and an absolute `root`:

     ```bash
     PYTHONPATH=. .venv/bin/python -m sharpa_bench.grimo24_kd20_manifests \
       --data_root <data directory> --out <manifest directory>
     ```

   - **New data:**

     ```bash
     PYTHONPATH=. .venv/bin/python -m sharpa_policy_protocol.dataset \
       --root <session root> --instruction "<default instruction>" --scene_dir projects/grimo/scenes \
       --val_fraction 0.1 --seed 0 --out <manifest path>.json
     ```

     - Only sessions whose `meta.json` is finalized and whose H5 has `complete=1` are included. Appearance variants of the same `recording_id` go to the same side of the split. At the end the script prints the number of train and val sessions.
     - `--scene_dir` uses `task.instruction` of each scene JSON as the instruction of that task's sessions, matched by `task.id` in `meta.json`. For Grimo tasks use `projects/grimo/scenes`. Sessions that match no task use `--instruction`.
     - `--task T01` (repeatable) includes only the given tasks. `--task_instruction T01="<instruction>"` overrides the instruction in the scene file.
   - `root` in a manifest is the absolute path at the time of writing. If the data has moved, add `--data_root <new location>` to `smoke`, `train` and `offline_eval`. The manifest does not need to change. A relative `root` (`.` in the `manifest.json` of the public dataset) is relative to the directory of the manifest.

3. **Pretrained weights.** Without `--pretrained`, `train` and `smoke` read `<root>/pretrained/<pretrained name>` and fail if the path does not exist. The training process gets `HF_HOME` set to `<root>/pretrained/hf_home` together with `HF_HUB_OFFLINE=1`, but only when that directory exists. `TORCH_HOME` defaults to `<root>/pretrained/torch_home`.

   | Policy | Directory under `<root>/pretrained/` | Source |
   |---|---|---|
   | `pi0` | `pi0_base_pytorch` | Converted from the JAX `pi0_base`, see below |
   | `pi05` | `pi05_base_pytorch` | Converted from the JAX `pi05_base`, see below |
   | `gr00t_n1_7` | `gr00t_n17_3b` | `nvidia/GR00T-N1.7-3B`. The backbone `nvidia/Cosmos-Reason2-2B` is a gated repository, and the complete repository must be in the HF cache |
   | `dm05` | `dm05` | `hf download Dexmal/DM05 --local-dir <root>/pretrained/dm05 --exclude replay.mp4` (the README uses the `hf` of the dm05 environment). No conversion |
   | `lingbot_vla` | `lingbot-vla-4b` and `Qwen2.5-VL-3B-Instruct` | `robbyant/lingbot-vla-4b` and `Qwen/Qwen2.5-VL-3B-Instruct`. No conversion. The tokenizer is always read from `<root>/pretrained/Qwen2.5-VL-3B-Instruct` |
   | `molmoact2` | `MolmoAct2` | `allenai/MolmoAct2`. No conversion. Also needs the `Qwen/Qwen3-4B` tokenizer in the HF cache |
   | `fastwam` | `fastwam_wan22_d01` | `Wan-AI/Wan2.2-TI2V-5B` in `Wan-AI/Wan2.2-TI2V-5B/`, and the umt5 tokenizer of `Wan-AI/Wan2.1-T2V-1.3B` in `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/`. The `prepare` command before training generates the ActionDiT |
   | `touchwam` | `TouchWAM-Pretrain` | `PHANES-AI/TouchWAM-Pretrain`. No conversion |
   | `openwam` | `OpenWAM-Alpha-Pretrain-Foundation-Model` | `OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model`. No conversion |
   | `internw0_delta` | `internw0_delta_d01` | See [internw0_delta/README.md](../../../sharpa_policy_zoo/internw0_delta/README.md) for the directory layout: the weights listed in the upstream `docs/models.md`, `pretrain.pt` (`InternRobotics/InternW0-Delta-Base`), `RynnBrain1.1-2B/`, and the Wan VAE and umt5 converted by DiffSynth |
   | `act`, `dp` | none | The first ACT training downloads the ImageNet weights of ResNet18 from torchvision. On an offline node put them in `$TORCH_HOME/hub/checkpoints/` beforehand |

   For weights that only need a download, use `uvx hf download <repository> --local-dir <root>/pretrained/<directory>`. NVIDIA's Cosmos-Reason2-2B needs an accepted license on its page and a login (`uvx hf auth login`).

   The JAX weights of π0 and π0.5 are in openpi's public storage. Download them with `gsutil -m cp -r gs://openpi-assets/checkpoints/pi0_base <directory>` (`pi05_base` for π0.5). They must be converted to PyTorch once. The conversion script uses `sharpa_policy_zoo/pi0/.venv` in the repository by default. If `launch env pi0` has already built the environment, set `PYTHON=<root>/envs/pi0/<hash>/project/.venv/bin/python` and skip `setup_env.sh`. The script clones openpi from GitHub and checks out the commit pinned by the environment. Its first argument is the directory that contains `params/`:

   ```bash
   bash sharpa_policy_zoo/pi0/setup_env.sh
   bash sharpa_policy_zoo/pi0/convert_base_weights.sh <pi0_base directory> <root>/pretrained/pi0_base_pytorch
   bash sharpa_policy_zoo/pi05/convert_base_weights.sh <pi05_base directory> <root>/pretrained/pi05_base_pytorch
   ```

   **Memory:** The conversion reads the checkpoint into host memory as float32 and then builds a PyTorch copy. The peak is above 32 GB. Convert only on a training server, never on a machine with 32 GB or less. There the system runs out of memory and kills processes.

4. **Build the environment.**

   ```bash
   .venv/bin/python -m sharpa_bench.launch env <policy>
   ```

   - This needs `uv`. The environment is built in `<root>/envs/<env>/<hash>/`, where the hash covers the definition files in `sharpa_policy_zoo/<env>/`. When it is done, `READY` and `ENV_INFO.json` are written. The build log is `setup.log` in the same directory. A complete environment is reused. `pi05` shares the environment of `pi0`, and `gr00t_n1_7` uses `gr00t_n17`.
   - A failed build leaves a directory without `READY`. Read `setup.log`, then rebuild with `--rebuild_incomplete`.
   - Do not install packages into a finished environment by hand. `train` and `node` check the package fingerprint before they start and fail if it differs.
   - If the download addresses in `uv.lock` cannot be reached, replace them with mirrors through `SHARPA_BENCH_LOCK_MIRRORS="<original address prefix>=<mirror address prefix> …"`. The hashes are still checked. If the flash-attn wheel downloads slowly, put it in `<root>/wheels/<env>/`, and the build uses it automatically.
   - The smoke run builds the environment itself. Before a direct `train` you must build it first.

5. **Smoke run.** Run the whole chain once before the real training. It also needs the weights from step 3:

   ```bash
   .venv/bin/python -m sharpa_bench.launch smoke <policy> --track <track> --manifest <manifest> \
     [--data_root <data directory>] [--pretrained <weights directory>] [--gpus N]
   ```

   It does the following in order:

   - Builds the environment if there is none.
   - Takes the first `--sessions` (default 2) training sessions and 1 validation session of the manifest. If the manifest has no validation session, it borrows the next training session. It trains a few steps with `smoke.train_args` of the registry. The number of GPUs defaults to `smoke.gpus` (1 for ACT and DP, 4 for the others). The run directory is `<root>/runs/<policy>/<UTC time>_<track>_smoke`.
   - Starts the policy server on a free port with the smoke serve command and waits up to `--serve_timeout` (default 900 s).
   - Sends the first `--rows` (default 60) rows of the validation session to the server one by one as an offline evaluation. The result is `smoke_offline_eval.json` in the run directory, and the server log is `logs/smoke_serve.log`.

   The run has passed when it finally prints `smoke <policy>: passed`. If it fails, read `logs/node0.log` or `logs/smoke_serve.log` in the run directory. MolmoAct2 must be exported before it can be served, so its smoke run checks only up to training. TouchWAM, OpenWAM and InternW0-Delta have no smoke configuration, and `smoke` fails for them. Build their environment with `launch env`, then do one short training with `train` (add `-- training.max_steps=40 training.save_steps=40` for TouchWAM, `-- --stop-after-optimizer-steps 20` for OpenWAM, `-- --max-steps 20` for InternW0-Delta). Then export and serve as in step 7. The smoke run only checks the chain. Its errors say nothing about the quality of the policy.

6. **Train.**

   ```bash
   .venv/bin/python -m sharpa_bench.launch train <policy> --track <track> --manifest <manifest> --gpus 8 \
     [--data_root <data directory>] [--pretrained <weights directory>] [--name <label>] --detach [-- <the policy's own training arguments>]
   ```

   - The launcher copies `sharpa_policy_protocol`, `sharpa_policy_zoo` and `sharpa_bench` of this checkout to `source/` in the run directory. Uncommitted changes are also saved as `source.diff`. Training runs from this snapshot, so later code changes do not affect it.
   - The run directory is `<root>/runs/<policy>/<UTC time>_<track>[_<label>]/`. It holds `run.json` (command, data, weights and status), `manifest.json` (a copy of the manifest), `logs/node<rank>.log` and the policy's own output `train/`.
   - Arguments after `--` are appended unchanged to the `train` command of the registry. Use them to change the number of steps, the batch size and so on. For example, `sharpa_bench/train_grimo24_kd20.sh` passes `-- --max_steps <steps>` to LingBot-VLA. Argument names differ between policies. Follow the policy's `train.py` and README.
   - Without `--detach`, training runs in the foreground and stops when the terminal closes. Use `--detach` for long trainings. The launch log is then `logs/launch.log`, and the training output is `logs/node0.log`.
   - Policies with `prepare` in the registry first run it once on node 0 (GR00T converts the data to a LeRobot dataset, and FastWAM, TouchWAM, OpenWAM and InternW0-Delta preprocess it). `PREPARED` is written when it is done, and then training starts.
   - See the progress:

     ```bash
     .venv/bin/python -m sharpa_bench.launch status [<policy>]
     ```

     It prints one line per run: the status (`prepared`, `running`, `finished`, `failed`), the time of the latest log and the latest checkpoint directory (`train/checkpoints/*` or `train/checkpoint-*`).
   - **Several nodes:** `<root>` must be on storage shared by all nodes. The number of nodes, the rank and the address of the main node come from `WORLD_SIZE`, `RANK` and `MASTER_ADDR` of the job environment (`MASTER_PORT` defaults to 29500).
     - In the job, run `train … --nodes N` on the worker with rank 0. It writes the run directory, prints its path and then starts training on this worker. On every other worker run `.venv/bin/python -m sharpa_bench.launch node <run_dir>` with that path.
     - Outside such a job, `train … --nodes N` also writes the run directory, but then stops with `run.json expects N nodes, this job has 1`. With `--detach` this message is only in `logs/launch.log`. The run directory is complete and has the status `prepared`. To start it, run the `node` command above on every worker of a job with N nodes.
   - **Without the launcher:** For example, to debug in a local checkout, use the policy's own torchrun command from the README. For π0 on one node with 8 GPUs:

     ```bash
     bash sharpa_policy_zoo/pi0/setup_env.sh
     PYTHONPATH=. sharpa_policy_zoo/pi0/.venv/bin/torchrun --standalone --nproc_per_node 8 \
       -m sharpa_policy_zoo.pi0.train --run_config sharpa_policy_zoo/pi0/configs/core.json \
       --manifest <manifest path>.json --run_dir <output directory> --pretrained <root>/pretrained/pi0_base_pytorch
     ```

     Such a run has no source snapshot and no `run.json`, and `launch status` does not show it.

7. **Export and start the policy server.** The policy server (PolicyServer) loads the trained model onto a GPU and waits on a WebSocket port. The simulation (`BenchRemotePolicy` in Arena) or a checking tool (`offline_eval`, visualize-d01-policy-vs-gt) connects to this port. It sends an observation at every control step and receives an action chunk when it needs new actions, for example the joint targets of the next 25 steps. The server and the simulation can run on different machines.

   To start the server, fill in the policy's `serve` command from the registry. Replace `{python}` with `$ENV_DIR/project/.venv/bin/python`, `{out}` with `$RUN/train`, and `{track}` and `{port}` with the track and port. Add `PYTHONPATH=$RUN/source`. The smoke run starts its server in the same way. For π0:

   ```bash
   RUN=<root>/runs/<policy>/<run_id>
   ENV_DIR=$(.venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["env_dir"])' $RUN/run.json)
   PYTHONPATH=$RUN/source $ENV_DIR/project/.venv/bin/python -m sharpa_policy_zoo.pi0.policy_model \
     --run_dir $RUN/train --step <step> --port 8000
   ```

   | Policy | Checkpoint (under `$RUN/train/`) | Serving |
   |---|---|---|
   | `act`, `dp` | `policy_last.pt`. ACT also has `checkpoints/epoch_N.pt`, DP also has `checkpoints/step_N.pt` | `policy_last.pt` by default. `--checkpoint checkpoints/<file name>` chooses another |
   | `pi0`, `pi05` | `checkpoints/<step>/` | `--step` chooses the step, the latest by default |
   | `dm05` | `checkpoint-<step>/` | Same as above |
   | `lingbot_vla` | `checkpoints/global_step_<step>/` | Same as above. On another machine give the Qwen directory with `--tokenizer` |
   | `gr00t_n1_7` | `checkpoint-<step>/` | `--checkpoint_dir $RUN/train/checkpoint-<step> --track <track>`. To read the HF cache offline, the README adds `HF_HUB_OFFLINE=1` |
   | `molmoact2` | `checkpoints/step<N>/` | Must be exported first, then `--run_dir <export directory>` |
   | `fastwam` | `weights.pt`, or the latest `checkpoints/weights/step_*.pt` if there is none | `--checkpoint` chooses another |
   | `touchwam` | `<timestamp>/checkpoint_step_<step>.safetensors` | Export first, then `--run_dir $RUN/train --step <step>` |
   | `openwam` | `checkpoints/step_<step>/`. A training that ends normally also writes the export directory `exports/step_<step>/` | `--run-dir $RUN/train/exports/step_<step>`. Export other steps first |
   | `internw0_delta` | `checkpoints/weights/` | Export to `final/` first, then `--run-dir $RUN/train/final --weights-root <weights directory> --upstream <upstream in run.json>` |

   Export:

   ```bash
   # MolmoAct2 must be exported to the Hugging Face format. This also needs the Qwen/Qwen3-4B tokenizer in the HF cache
   PYTHONPATH=$RUN/source $ENV_DIR/project/.venv/bin/python -m sharpa_policy_zoo.molmoact2.export_checkpoint \
     --run_dir $RUN/train --step <step> --out <export directory>
   # Optional for π0, π0.5, DM0.5 and LingBot-VLA: keep only the files needed for inference. The export directory is the --run_dir of policy_model (π0.5 also uses the pi0 export)
   PYTHONPATH=$RUN/source $ENV_DIR/project/.venv/bin/python -m sharpa_policy_zoo.pi0.export_checkpoint \
     --run_dir $RUN/train --step <step> --out <export directory>
   ```

   - For DM0.5 and LingBot-VLA use the modules `sharpa_policy_zoo.dm05.export_checkpoint` and `sharpa_policy_zoo.lingbot_vla.export_checkpoint` with the same arguments. For FastWAM use `sharpa_policy_zoo.fastwam.export_checkpoint --config $RUN/train/config.yaml --checkpoint <step_*.pt> --out <export directory>`.
   - For TouchWAM use `sharpa_policy_zoo.touchwam.export_checkpoint --run_dir $RUN/train --step <step>`. It writes to `$RUN/train/checkpoints/<step>/` and needs one GPU to encode the instructions. For OpenWAM use `sharpa_policy_zoo.openwam.export_checkpoint --run-dir $RUN/train --step <step> --out <export directory>`. For InternW0-Delta use `sharpa_policy_zoo.internw0_delta.export_checkpoint --run-dir $RUN/train [--step <step>]`. By default it exports the latest step to `$RUN/train/final/`.
   - The MolmoAct2 export reads the sharded checkpoint on the CPU and needs about 2 × 22 GB of memory. Run it only on a server.
   - Do not put export directories in the repository.
   - The public checkpoints from [GrimoArena-checkpoints](https://huggingface.co/Sharpa-Robotics/GrimoArena-checkpoints) need no training or export. How to download, serve and evaluate them is in [evaluate-d01-policy](../evaluate-d01-policy/SKILL.md#released-checkpoints).

   Once the server is started:

   - Start the server first. A client that connects waits until the model is loaded. The smoke run treats the server as up when its port accepts a connection. π0 and DM0.5 run one inference as a warm-up before they serve. Redirect the server log to a file yourself.
   - The server's `--exec_horizon` decides how many steps of each chunk are executed before the next inference. The default is 25 for π0, π0.5, DM0.5, LingBot-VLA and MolmoAct2, 16 for TouchWAM, 8 for GR00T, and the trained `n_action_steps` for DP. ACT predicts a new chunk at every step and averages the overlapping chunks (temporal aggregation). Only with `--no-temporal_agg` does it execute `--exec_horizon` steps of a chunk. FastWAM uses `--execute-steps` (default 32; the benchmark results use 24). OpenWAM (32) and InternW0-Delta (10) are fixed. Use the same setting in the closed-loop evaluation.
   - Choose the GPU with `--device cuda:N`.
   - By default the server listens only on the local machine. If the simulation runs on another machine, forward the port with SSH, or add `--host 0.0.0.0` only in a trusted internal network. The protocol has no authentication and no encryption.
   - Keep the server running if the next step needs it, and give its address and port in the delivery. Otherwise stop the server you started.

8. **Check.** Run an offline evaluation on the validation sessions. The manifests of the public data have no validation sessions, so add `--split train` (optionally with `--max_episodes` to look at only a few):

   ```bash
   .venv/bin/python -m sharpa_bench.offline_eval --embodiment sharpa_d01 \
     --manifest $RUN/manifest.json --track <track> --host <server address> --port 8000 \
     [--data_root <data directory>] --out $RUN/offline_eval_step<step>.json
   ```

   - It sends the recorded observations of the validation sessions to the server row by row and compares the executed joint targets with the recorded targets of the next row. The error is in rad. Observations always come from the recording and drift does not accumulate, so this is an open-loop imitation error, not a success rate.
   - `--track` defaults to `core`. Give any other track explicitly, and it must match the server. If training used `--data_root`, pass the `data_root` in `run.json` here. `--max_episodes` and `--max_rows` give a quick first look. `--split train` shows the fit on the training sessions.
   - The output has `mae_rad` (overall), `mae_rad_by_part` (by body part) and `mae_rad_by_episode`. Compare checkpoints on the same manifest. The errors by part show whether a body part was not learned. The README records this for the hands and torso of LingBot-VLA.

   Then continue with a related skill:

   - [visualize-d01-policy-vs-gt](../visualize-d01-policy-vs-gt/SKILL.md): connects to the same server, replays one recording chunk by chunk and compares the policy with the ground truth in 3D in rerun. Use it to look at open-loop drift and chunk switches.
   - [evaluate-d01-policy](../evaluate-d01-policy/SKILL.md): closed-loop evaluation in simulation. The `policy` of the experiment configuration is `sharpa_bench.bench_remote_policy.BenchRemotePolicy` with `track`, instruction and port. Tactile tracks need an experiment configuration with `enable_tactile: true`. To evaluate one checkpoint completely on the 24 Grimo tasks under the evaluation setting, use `projects/grimo/evaluation/eval_checkpoint.sh <run_dir> <step> <variant> <gpus>`, which starts the servers itself.

## Delivery

Report to the user:

- Policy (registry name) and track
- Name or path of the manifest, number of train and val sessions, and the `--data_root` if one was used
- Absolute path of the run directory and the status in `run.json`. For several nodes, give the number of nodes and the GPUs per node
- Whether the smoke run passed, and the path of `smoke_offline_eval.json`
- Step of the checkpoint used, and the export directory if there is one
- Server command, host and port, and whether the server is still running
- `mae_rad` and `mae_rad_by_part` of the offline evaluation, the number of sessions and rows, and the path of the result JSON

Also state that the offline error is an open-loop result and cannot replace a closed-loop evaluation. For that use
evaluate-d01-policy.
