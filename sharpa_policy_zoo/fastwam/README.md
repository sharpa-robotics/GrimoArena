# FastWAM on D01

This package owns preprocessing, training, export and inference. Arena owns tasks, environments and evaluation
orchestration. The official FastWAM implementation is an editable dependency pinned to
`7faa71108368fbb3b6885649f112af607427a2d4`, not copied into this repository.

## Contract

- Default mobile69; optional core66. Joint order, camera sizes and 30Hz rate come from the public protocol.
- The public EpisodeReader supplies original H5 data. Observation t predicts commands t+1 through t+32.
  Shared manifest end_rows and train/validation membership are preserved.
- The same current measured state anchors all 32 arm/hand delta targets. Torso and chassis remain absolute.
  FastWAMPolicyModel reconstructs absolute protocol commands before returning ActionFrame dictionaries.
- Native train-only z-score normalization and native 384x320 three-camera layout are retained. The pinned
  FastWAM RoboTwin recipe has no color jitter; it is distinct from the OpenWAM augmentation recipe.
- SessionPolicyServer subclasses the public PolicyServer. It shares weights, isolates per-connection state
  and runs inference on one thread. It uses the ordinary client with per-control-step observations.

## Training

Run from the Arena root with the public launcher:

```bash
.venv/bin/python -m sharpa_bench.launch env fastwam
.venv/bin/python -m sharpa_bench.launch train fastwam --track mobile --gpus 8 --nodes 4 \
  --manifest /path/to/shared-manifest.json --data_root /path/to/episodes \
  --pretrained /path/to/fastwam-weights
```

Defaults follow the official RoboTwin recipe with 5 epochs, 8 per GPU and a global batch of 1024 (16 per GPU on
64 GPUs upstream); accumulation is derived from WORLD_SIZE, 4 on 32 GPUs. Pass --global-batch or --grad-accum, and
--steps, only for deliberate deviations. It consumes the launcher's torchrun topology instead of spawning another
launcher.
Preparation computes train-only statistics and native ActionDiT/T5 assets; this requires GPU and existing offline
weights. A train-only manifest must explicitly declare validation_mode: none; a shared benchmark manifest with an
empty val split, as in the released dataset, is imported as train-only. Validation results are not invented.
Preparation needs three more fields in each session's `meta.json`: `recording_id`, a task id (`task_id`, or `id` in
`task`) and `success: true`. The released dataset has them; add them to your own recordings.
Fine-tune on at least 4 GPUs: on 2 GPUs the ZeRO-1 parameter shards turn NaN after the first optimizer step.

Dependencies are isolated in this policy's pyproject.toml and uv.lock. Setup creates the pinned .upstream checkout;
FASTWAM_SOURCE_URL may point to an existing local Git mirror. Source snapshots find the built dependency through
SHARPA_POLICY_UPSTREAM. Data, weights and run artifacts stay outside Git.

## Frozen VAE cache

After normal data preparation, precompute whole training windows with the policy environment. This example
uses one node; use the same cache directory and an explicit torchrun topology for multi-node preparation.

```bash
<policy-python> -m sharpa_policy_zoo.fastwam.vae_cache \
  --prepared /path/to/run/prepared --weights-root /path/to/fastwam-weights \
  --cache-dir /path/to/run/vae-cache --plan-only
<policy-torchrun> --standalone --nproc_per_node 8 -m sharpa_policy_zoo.fastwam.vae_cache \
  --prepared /path/to/run/prepared --weights-root /path/to/fastwam-weights \
  --cache-dir /path/to/run/vae-cache --batch-size 1 --max-gib 100
```

Pass `--vae-cache /path/to/run/vae-cache` to the training entry (after the launcher's `--`). The default
without this flag remains online VAE encoding for compatibility. A completed cache bypasses JPEG decoding,
RGB resizing and VAE encoding for training. Validation retains native RGB/video evaluation; inference still
encodes live observations. The frozen VAE remains loaded for those paths.

Each 9-frame clip produces a BF16 `(48,3,24,20)` latent: 135KiB per training window, plus shard metadata.
Windows overlap; whole-episode latents cannot substitute for window-local causal VAE encoding. No noise,
flow timestep, projected proprioception or trainable feature is cached. Native first-frame conditioning and
padding are reconstructed unchanged, and new flow noise is sampled by the original loss on every step.

Shards are distributed by global rank, published atomically and reused after interruption. COMPLETE.json
appears only after every shard is published. Data order, trims, H5 sizes/mtimes, normalization, processing
source and the VAE checkpoint SHA256 are bound to the cache. Training also pins the completed cache marker;
changed data/weights or damaged shards fail explicitly. H5 identity uses size/mtime and manifest metadata,
not a full reread/hash of every recording. Use immutable recording storage.

The plan reports storage before GPU allocation. `--max-gib` bounds the estimated full cache size. Creation and
completed-cache verification check full shard hashes and finite values. Random training reads map the shard,
check its saved size/mtime/header, and touch/check only the selected row, with a two-shard per-worker LRU.
This avoids reading a full 128-window shard for every randomly sampled window. Encoding batch size and runtime
versions are recorded for reproducibility. Do not include cached latents in Git
or inference exports. CPU tests compare cached/native input preparation and proprioception gradients;
real-weight numerical and distributed acceptance is recorded with each executed training run.

## Export and inference

```bash
<policy-python> -m sharpa_policy_zoo.fastwam.policy_model --run-dir /path/to/train --port 8000
<policy-python> -m sharpa_policy_zoo.fastwam.export_checkpoint \
  --config /path/to/train/config.yaml --checkpoint /path/to/step_<step>.pt --out /path/to/export
<policy-python> -m sharpa_policy_zoo.fastwam.policy_model --run-dir /path/to/export \
  --weights-root /path/to/fastwam-weights --port 8000
```

The model predicts 32 steps. `--execute-steps` sets how many of them are returned per request (default 32); the
benchmark results use `--execute-steps 24`.

An export contains trained weights, config, normalization and T5 cache. Pretrained VAE assets remain an explicit
external dependency: `--weights-root` names their directory, which holds the Hugging Face repositories as
`Wan-AI/Wan2.2-TI2V-5B/` and `Wan-AI/Wan2.1-T2V-1.3B/`. A released export, whose config holds a `/REQUIRED/`
placeholder, needs it. Inference strictly restores trained tensors and validates
normalization track/dimensions and available run bindings. Resuming training requires the exact saved training
contract.

## CPU validation

```bash
SHARPA_POLICY_UPSTREAM=/path/to/pinned/FastWAM \
  <cpu-python> -m pytest --confcutdir=sharpa_policy_zoo/fastwam/tests sharpa_policy_zoo/fastwam/tests -q
```

Synthetic checks do not load real model weights or prove GPU/multi-node execution.

Completed checkpoints retain the latest two states by default. Optional execution.keep_checkpoints,
execution.pinned_steps and execution.storage_budget_gib control retention and the total policy-run directory
budget, including latent caches. A budget stop preserves the just-completed checkpoint.
