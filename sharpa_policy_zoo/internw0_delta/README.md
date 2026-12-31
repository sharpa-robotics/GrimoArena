# InternW0-Delta on D01

Post-trains [InternW0-Delta](https://github.com/Sage-PhysicalAI/InternW0-Delta) (MIT, pinned at `813b1d2`) from
the InternW0-Delta-Base checkpoint on D01 recordings, and serves it through the benchmark policy protocol.
Training and online inference run upstream code; this package supplies the D01
data source, the 80-slot vector layout, statistics, Hydra configs and the policy server.

## Contract

| Item | Value |
| --- | --- |
| Tracks | `mobile` (69 = 66 joints + 3 base velocities), `core` (66) |
| Observation / target pairing | observation at row `t`, targets at rows `t+1 … t+32` |
| Action representation | arm and hand joints (58): target minus the measured state at `t`, one anchor for all 32 steps; torso, neck and base (11): absolute |
| Returned actions | absolute joint targets; 10 per request (32 predicted, upstream replan cadence) |
| Cameras | head (left eye of the binocular frame), left wrist, right wrist |
| VAE canvas | 384×256: head 256×256 on top, wrists 128×128 below (upstream `single_canvas`) |
| Clip timing (30 Hz rows) | 33 frames = 32 actions, video stride 4 (9 frames), memory: episode first frame + frame `t−32` |
| Statistics | train sessions only; z-score over the 80 slots |

Slot layout in upstream's 80-dim canonical vector (`configs/pretrain/projections/robot.yaml`):

| D01 part | Slots |
| --- | --- |
| left arm 7 | 0–6 (left joints) |
| left hand 22 | 7–28 (left end-effector, gripper and hand) |
| lower body 5 | 29–33 (torso) |
| right arm 7 | 40–46 (right joints) |
| right hand 22 | 47–68 (right end-effector, gripper and hand) |
| neck 3 | 74–76 (head) |
| base vx, vy, wz | 77–79 (base) |

Slots 34–39 and 69–73 stay padded and are masked out of the loss.

## Deviations from the upstream RoboDojo post-training recipe

`recipe.DEVIATIONS` lists them; in short: D01 data source and slot layout; mixed delta/absolute actions; train-only
statistics; clip timing expressed in 30 Hz rows; wrist views resized 480×480 → 480×640 so the VLM receives three
equal-shape views; 5 epochs instead of 10; global batch 256 instead of 1024 (8 samples per GPU without accumulation on
32 GPUs). Everything else is
upstream RoboDojo: learning rate 5e-5 (not rescaled for the smaller batch) with cosine decay and weight decay 0.01,
seed 42, post-training from InternW0-Delta-Base, and color jitter
(brightness, contrast and saturation 0.3, gamma 0.15) on training video and VLM views. Because of the jitter, the VAE
and the VLM encode every sample online; only prompts are cached. Validation and inference images are not jittered.

## Workflow

```bash
bash sharpa_policy_zoo/internw0_delta/setup_env.sh
source sharpa_policy_zoo/internw0_delta/.venv/bin/activate   # `python` and `torchrun` below
```

`$W` holds the weights listed in upstream `docs/models.md` plus `pretrain.pt` (InternW0-Delta-Base) and
`RynnBrain1.1-2B/`. The converted Wan2.2 VAE and umt5 files of `DiffSynth-Studio/Wan-Series-Converted-Safetensors`
are not downloadable from Hugging Face; take them from the ModelScope repository of the same name.

```bash
python -m sharpa_policy_zoo.internw0_delta.prepare --manifest M --data-root D --track mobile --weights-root $W --out P
```

```bash
torchrun --nproc-per-node 8 -m sharpa_policy_zoo.internw0_delta.train --prepared P --weights-root $W --out RUN
```

```bash
python -m sharpa_policy_zoo.internw0_delta.export_checkpoint --run-dir RUN
```

```bash
python -m sharpa_policy_zoo.internw0_delta.policy_model --run-dir RUN/final --weights-root $W --port 8000
```

Training resumes the full state in `RUN` when one exists, otherwise it loads InternW0-Delta-Base weights. Gradient
accumulation follows from the world size so the global batch stays 256 (1 on 32 GPUs, 4 on 8); `--global-batch 1024`
restores the upstream batch. `--max-steps` shortens a run.

The server returns 10 of the 32 predicted steps per request, as in the benchmark results. On GPUs with
less than 112 KB of shared memory per block, such as the RTX 4090 (sm_89), it runs FlexAttention with smaller tiles
(`inference.SMALL_FLEX_TILES`), which change kernel tiling, not the attention result.

## Tests

CPU only, against the upstream checkout and synthetic H5 episodes; no weights are needed.

```bash
SHARPA_POLICY_UPSTREAM=sharpa_policy_zoo/internw0_delta/.upstream PYTHONPATH=. python -m pytest sharpa_policy_zoo/internw0_delta/tests
```
