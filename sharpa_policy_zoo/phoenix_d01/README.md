# Phoenix D01 training

Standalone mobile69 adaptation of Phoenix-MWA, packaged inside Sharpa Arena.
It includes frozen-feature caching, multi-node training, native full-state
checkpoint restore, trained export, and the public policy server protocol.
Model weights, datasets, features, run logs and deployment credentials are external.

## Setup and CPU checks

Use a separate Python 3.10 environment with PyTorch 2.7.1 and torchvision 0.22.1.
Install the matching accelerator wheels before the training extra. From this folder:

```bash
python scripts/bootstrap_upstream.py
python -m pip install -e '.[train,test]'
python -m pip install -e 'vendor/Phoenix-MWA[train]'   # upstream dependencies; without it `wam` does not import
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python scripts/check_cpu.py
python scripts/verify_frozen_source.py
```

`UPSTREAM.lock.json` pins the external Phoenix code. The bootstrap command only
checks out source; it installs no packages and downloads no weights. For offline
setup, pass `--source /path/to/an/existing/Phoenix-MWA/clone`. Existing modified or
incorrect upstream checkouts are rejected rather than overwritten.

Weights go inside the upstream checkout as real files or hard links (symbolic links that leave it are rejected):
`vendor/Phoenix-MWA/resources/encoders/{csvae.pt,dino110k.pt}` and `resources/pretrain/pretrain_256013.pt` from
`AnyverseDynamics/Phoenix-Encoders` and `Phoenix-Pretrain`; `checkpoints/Wan-AI/Wan2.2-TI2V-5B/` and
`checkpoints/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/` (tokenizer); and
`checkpoints/DiffSynth-Studio/Wan-Series-Converted-Safetensors/{Wan2.2_VAE.safetensors,models_t5_umt5-xxl-enc-bf16.safetensors}`.
`configs/core.json` lists them under `resources`.

The package pins DeepSpeed 0.18.9 for GPU training. CPU tests use synthetic H5 data,
tiny optimizer states and loopback WebSocket clients; they do not load a real model.
The upstream checkout and local `.venv` stay ignored by Git.

## Data contract

- State: 66 measured joint positions plus measured base-frame vx, vy, wz.
- Action: 69 targets (66 joint positions, 3 commanded base velocities vx, vy, wz in
  the body frame). Training labels for the 58 arm/hand axes are relative to the
  measured state at observation row t (the same anchor for all 32 steps); torso and
  base stay absolute. Serving adds the same current state back, so public responses
  are absolute.
- Normalization (contract v3mix): per axis, train-only q01/q99 with linear interpolation
  after the manifest `end_rows` cut, each unique control trajectory counted once
  (replays/appearance variants share a recording id). State uses every row; action uses
  every valid encoded label of every training window (padded steps excluded). q01 maps
  to -5 and q99 to +5, clamped to [-5, 5], so values outside [q01, q99] saturate. Axes
  with q99 - q01 < 1e-4 keep unit slope centered at q01; axes constant in training decode
  to that constant. Pad to 80 and mask the final 11 axes. Files with another
  normalization are rejected.
- Three 256x256 views: head, left wrist, right wrist. The recorded 640x480 head eye is
  first reduced to 480x360 (PIL bilinear). Every view is resized to 240x320 (official
  robotwin.yaml), then its smallest side to 256 (bicubic, antialias) and center cropped
  to 256x256 (official Joint96). Serving, validation and cached features use no RGB
  augmentation. Observation t supervises actions t+1 through t+32 and video
  t,t+4,...,t+32. Windows are rows t < rows - 4 (frame t+4 is real); later actions and
  frames repeat the last row and are masked.
- Initialization inherits every pretrained tensor, including the action encoder/head
  and proprio encoder; only the D01 prompt row 19 is new.
- Dataset preparation is train-only. It does not silently introduce validation
  data or replace commanded base velocity with measured velocity.

## Training workflow

The supported module entry points provide `--help` without starting GPU work:

```bash
python -m phoenix_d01.prepare --help
python -m phoenix_d01.initialize --help
python -m phoenix_d01.precompute --help
python -m phoenix_d01.pilot --help
python -m phoenix_d01.plan --help
python -m phoenix_d01.train --help
python -m phoenix_d01.artifacts --help
python -m phoenix_d01.server --help
```

1. Prepare the explicit dataset manifest and fit train-only normalization.
2. Supply the pinned external encoder/pretrain resources and build a new mobile69
   initialization. Bundles for the 66-axis `core` interface are rejected.
3. Encode the prompt features: `precompute --text-only` on one assigned GPU.
4. Generate the recipe with `plan --text-features ... --precision-report ...`
   (BF16 parameters, FP32 Adam master state, FlexAttention, ZeRO1, after a real
   precision probe). The report comes from `benchmark probe --prepared ... --cache ...
   --initialization ... --upstream-root ... --output ...` on one GPU, whose cache is a
   pilot made by `precompute --pilot-windows 64`. The probe compares gradients on a single pilot window, so a
   pilot from a few similar sessions can exceed the tolerance (a 4-session T01–T04 subset failed, one session of
   each of the 24 tasks passed); build the prepared data from several tasks before suspecting the kernels.
5. Launch training with `PHOENIX_ALLOW_GPU=1 torchrun ... scripts/gpu_entry.py train --recipe ... --prepared ...
   --initialization ... --upstream-root ... --text-features ... --output ...`. Every step encodes
   the augmented RGB windows with the frozen Wan VAE and DINO/CSVAE encoders.
   Native resume validates recipe, sampler cursor, model/optimizer/scheduler state
   and per-rank RNG; augmentation is seeded by the sampler cursor, so resumed
   inputs are identical. Export is distinct from initialization and rejects
   incompatible normalization/contracts.

`plan --visual-features cached` trains on precomputed visual features, which cannot be
augmented: build a pilot cache and verify online/cached parity with `pilot`, then
validate the full cache and pass `--cache`/`--pilot-report` to `train`.

Global batch is world size times per-device microbatch times accumulation.
A recipe must match its exact model, prepared data, feature and runtime identities.
`configs/core.json` is an inherited template; use the generated prepared core config.

## Serving

Run the server from this folder: it has its own copy of `sharpa_policy_protocol`.

```bash
PHOENIX_ALLOW_GPU=1 python -m phoenix_d01.server --export <export> --upstream-root <Phoenix-MWA> \
  --text-features <text-features> --port 23520
```

`--text-features` takes the artifact of step 3, so the 11 GB T5 encoder is not loaded and an instruction outside
the training prompts raises. Use it when the simulator shares the GPU: the server then peaks at about 25 GB. Without
it, T5 encodes the prompt on every request. Each request returns all 32 predicted steps.

## Training recipe

`plan` defaults to the official Phoenix-MWA RoboTwin post-training recipe
(`docs/ROBOTWIN.md`, `configs/task/robotwin_posttrain.yaml`, `configs/data/robotwin.yaml`);
Phoenix has no released RoboDojo recipe.

| Setting | Official RoboTwin | D01 |
|---|---|---|
| Global batch | 512 = 64 GPUs x 8 | 512 = 32 ranks x 8 x accumulation 2 |
| Optimizer | AdamW 5e-5, cosine to 5e-7, 5% warmup, wd 0.01, seed 42 | same |
| Precision | BF16, ZeRO-1 | BF16 parameters, FP32 master/moments, ZeRO-1 |
| Epochs | 50 | 5 |
| Visual features | online frozen encoders | same |
| Color jitter | brightness 0.2, contrast 0.2, saturation 0.25, gamma 0.1 | same |
| Illumination | RGB gains 0.8-1.2 (p 0.7), shadow depth 0.15-0.35, sigma 0.25-0.6 (p 0.7) | same |
| Camera jitter | crop scale 0.95-1.0 (p 0.5), `cam_high` only | same, head camera only |
| Sensor noise | off | off |
| Checkpoints | every 5000 steps | every 5000 steps and every epoch |

Augmentation draws one parameter set per window, shared by all nine frames and
three views, training only. Per view: 240x320 resize, head-camera crop and
illumination, smallest-side 256 resize and center crop, then color jitter.

Optimizer: AdamW betas (0.9, 0.95) and eps 1e-8 as upstream `wam.trainer`; global batch
512, 5e-5 cosine to 5e-7 with 5% warmup, weight decay 0.01, gradient clip 1. Activation
checkpointing is off as in `robotwin_posttrain.yaml`; `plan --activation-checkpointing`
is a memory fallback that does not change numerics.

D01 keeps its own interface: mobile69 data at 30 Hz, absolute wire actions (mixed delta/absolute labels), the
manifest `end_rows` cut, and the trainable D01 prompt row 19.

Real GPU entry points require `PHOENIX_ALLOW_GPU=1` and an explicitly allocated
CUDA device. Installing this package or running its CPU checks starts no training.

## Source reproducibility

`provenance/frozen-model-source.json` records the exact 33 source files of training
release `18b188c39e4b5761d64420436fdf59e09c5536eaf2a1440c7ec0a6352d1653b3`.
The adjacent source-only archive preserves their original bytes and hashes before
repository formatting. To extract into a new directory:

```bash
python scripts/verify_frozen_source.py --output /tmp/phoenix-frozen-source
```

The readable source tree is maintained under repository lint/format rules.
Formatting changes byte hashes. Existing recipe/cache/checkpoint proofs continue
to refer to their frozen source; do not substitute this development tree into an
existing hash-bound run or relabel old artifacts. Keep the matching frozen runtime
for exact reproduction, and generate/validate new identities for new runs.
The archive includes source only, not the upstream checkout or execution artifacts.
See `NOTICE.md` and `SOURCES.json` for attribution.

## Scripts

- `bootstrap_upstream.py`: check out the pinned Phoenix-MWA source.
- `check_cpu.py`: CPU-only lint and test pass with CUDA hidden.
- `verify_frozen_source.py`: verify or extract the frozen source of the training run.
- `gpu_entry.py`: torchrun entry for `precompute` or `train`, e.g.
  `torchrun ... scripts/gpu_entry.py train --recipe ... --prepared ...`.
- `training_report.py`: read-only all-rank metrics summary and plots for a run.

Host-side model construction and reads of non-ZIP checkpoints are limited per node.
The number of concurrent loaders is one per 120 GiB of usable host RAM (cgroup
limit included), capped at the local rank count: 2 on 256 GiB nodes, 8 on 1 TiB
pods. Set `PHOENIX_LOAD_SLOTS` to override it.

Cluster orchestration (job submission, node transport, queues) is deliberately
not part of this package. Core modules take every artifact path as an argument.
