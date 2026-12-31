---
name: visualize-d01-policy-vs-gt
description: Feed one recorded D01 trajectory chunk by chunk to a trained policy (pi0, pi0.5, ACT, DP, GR00T or any PolicyServer), join the executed joint targets of the chunks into a whole trajectory, and replay it in 3D in rerun together with the ground truth (GT) of the dataset. The policy is the solid robot and GT is a blue translucent ghost, with synchronized joint curves and errors beside them. Use for an open-loop check of how a policy fits training or validation data and how it switches between chunks. For closed-loop success rates use evaluate-d01-policy.
---

# Visualize a D01 policy against GT

This is an open-loop replay. Every observation comes from the recording, and the policy's output does not affect later
states. It therefore shows only the imitation error, not closed-loop drift. The metrics are defined as in
[offline_eval](../../../sharpa_bench/offline_eval.py). This skill adds the 3D replay and a curve for each joint.

## Inputs

| Item | How to specify it |
|---|---|
| Policy | A running PolicyServer (`host:port`), started from the released weights, or from a run directory `runs/<policy>/<run_id>` and a checkpoint step |
| GT trajectory | One of three: `--task T04 [--pick N]` takes the N-th session of the task in the manifest, train before val; `--session <name>`; `--episode_dir <session directory> --instruction "<instruction>"`, which can be a recording outside the manifest |
| Manifest | For released weights, the `manifest.json` that comes with the public data, given with `--manifest` together with `--track`. For your own run, `<run_dir>/train/manifest.json` by default, or `<run_dir>/manifest.json` saved by the launcher if there is none. Both are the manifest the run was trained with, so the selected data is always from its training or validation sessions. `--manifest` chooses another |
| Executed steps | Set by the server. For example, `--exec_horizon 25`, the default of pi0, executes 25 steps of each chunk |

To look at data the model has not seen, prefer val sessions (the output names the split) or give a new recording with
`--episode_dir`. The base pose and the joints outside the action (passive hand joints, wheels of the base) use recorded
values. They come from `trace.hdf5` in the session directory, or from the simulation trajectory in `recording.hdf5` if
there is no `trace.hdf5` (as in the public dataset). Without either (a Platform session has only the `.h5`), the base is
placed at the origin and these joints are zero, and the output says so.

**With the public data and weights:** one session (about 150 MB) and the weights of one policy are enough. ACT and DP
have one model per task, so the task of the session and of the weights must be the same. `<root>` is `SHARPA_BENCH_ROOT`,
or `~/sharpa_bench` if it is not set.

```bash
uvx hf download Sharpa-Robotics/GrimoArena --repo-type dataset --local-dir <root>/grimo_data \
  --include "T10_plate_to_rack/manifest.json" --include "T10_plate_to_rack/2026-11-26_11-10-46-a2f2075a/*"
uvx hf download Sharpa-Robotics/GrimoArena-checkpoints --include "act/T10/*" --local-dir <root>/released
```

## Which machine to use

The scripts and commands are the same in both cases. Only the machine for steps 1–2 differs, and whether the `.npz` must
be copied. Steps 3–4 need a display and always run on the local machine.

| | Data and checkpoint on the local machine | Data and checkpoint on a server |
|---|---|---|
| 1–2. Policy server and `record_chunks.py` | Local machine, which may use its GPU | A server that can read the data. Use the CPU or an idle GPU, not a card that an evaluation is using |
| Intermediate output | No copy needed | Copy the `.npz` (a few MB) to the local machine. Do not download the recordings |
| 3–4. `build_rrd.py` and rerun | Local machine | Local machine |
| Notes | The local machine needs the policy's environment (such as `sharpa_policy_zoo/pi0/.venv`) and the checkpoint. If the data path in the manifest points to a server, replace it with a local path through `--data_root` | Do not generate the `.rrd` on the server. It holds two meshes at full precision, about 150 MB, and is slow to transfer. Generating it locally takes only ten to twenty seconds |

## Steps

1. **Start the policy server.** For the released weights, build the environment with `launch env <policy>` and start the server as in [Released checkpoints](../evaluate-d01-policy/SKILL.md#released-checkpoints), for example for ACT, where `$ENV_PY` is the `project/.venv/bin/python` of the environment:

   ```bash
   PYTHONPATH=. $ENV_PY -m sharpa_policy_zoo.act.policy_model --run_dir <root>/released/act/T10 --port 8199
   ```

   For your own run, use a machine that can read the run directory and the data, with the same start command as in [eval_checkpoint.sh](../../../projects/grimo/evaluation/eval_checkpoint.sh). Set `PYTHONPATH=<run>/source`, use `project/.venv/bin/python` under the `env_dir` in run.json, and add `--port`. For pi0 / pi0.5:

   ```bash
   PYTHONPATH=$RUN/source $ENV_DIR/project/.venv/bin/python -m sharpa_policy_zoo.pi0.policy_model \
     --run_dir $RUN/train --step <step> --exec_horizon 25 --device cpu --host 127.0.0.1 --port 8199
   ```

   - pi0 can use `--device cpu`. One inference takes about 1–2 s, and a trajectory finishes in a few minutes without using a GPU that an evaluation needs.
   - Before you use a GPU, confirm that the card is idle.
   - `record_chunks.py` waits until the server has loaded its model. Do not connect another client, such as a running evaluation, to the same server: each new client resets it.

2. **Replay by chunk and record.** Run with the Python of the Arena checkout on the same machine:

   ```bash
   .venv/bin/python skills/user/visualize-d01-policy-vs-gt/scripts/record_chunks.py \
     --run_dir $RUN --task T04 --port 8199 --out <dir>/T04_pick0.npz
   ```

   With released weights there is no run directory. Give the manifest and the track instead. `--task` counts only the sessions that are on disk:

   ```bash
   .venv/bin/python skills/user/visualize-d01-policy-vs-gt/scripts/record_chunks.py \
     --manifest <root>/grimo_data/T10_plate_to_rack/manifest.json --track mobile --task T10 --port 8199 --out <dir>/T10_pick0.npz
   ```

   It calls `update_obs` for every row and `get_action` when the previous chunk is used up, as offline_eval does. At the end it prints the number of chunks and the overall MAE.

3. **Generate the rerun recording.** Run with Arena's `.venv` on the local machine. It needs Newton, rerun, trimesh and scipy:

   ```bash
   .venv/bin/python -I skills/user/visualize-d01-policy-vs-gt/scripts/build_rrd.py <dir>/T04_pick0.npz <dir>/T04_pick0.rrd
   ```

   - The robot model is `sharpa_d01/assets/d01_robot.usdc` with its original visual meshes, about 2.87 million vertices per robot.
   - A trajectory of 1100 rows takes about 15 s and gives a file of about 150 MB. The memory peak is about 10 GB. When memory is short, limit it with `systemd-run --user --scope -p MemoryMax=20G`.
   - The script prints the largest displacement of a body of both robots over the whole trajectory. A value near 0 means that the joint mapping is wrong.

4. **Open it.** Run on a machine with a display:

   ```bash
   .venv/bin/rerun <dir>/T04_pick0.rrd
   ```

   If the user needs to see the window, run it in one of the user's terminal tabs.

5. **Clean up.** Stop the policy server started in step 1 and confirm that no process is left.

## What the views show

- **3D:** The solid robot is the policy target in the robot's own material colors. The blue translucent robot is the GT target of the same row. Where they coincide you see only a light blue, and where they differ the blue ghost shows.
- **Base:** At the start of each chunk the base is aligned with the recorded base pose of that row. It is then integrated with the velocity commands of the chunk, so the base error does not accumulate across chunks.
- **Time axis `row`:** The recorded control step, 30 Hz. Row r shows the target executed after the observation of row r. The r-th step of the joined policy trajectory is compared with row r+1 of GT.
- **Bottom left:**
  - `model input at chunk start`: the head camera image of each chunk request at half resolution. It stays the same within a chunk. With 25 executed steps it changes every 0.83 s, which is normal.
  - Error curves: the mean |pred−GT| (rad) of the right arm, left arm and torso. Yellow triangles mark the chunk starts.
- **Tabs on the right:** GT and policy curves (rad) of every joint of the right arm, left arm and torso.

## Delivery

Report to the user:

- Policy and checkpoint
- Session name, its split and its task
- Number of chunks and the MAE
- Absolute path of the rrd file and the command to open it

Also state that this is an open-loop result on training or validation data and cannot replace a closed-loop evaluation.
