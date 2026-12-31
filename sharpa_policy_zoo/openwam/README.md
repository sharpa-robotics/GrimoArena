# OpenWAM on D01

This package contains preprocessing, training, checkpoint export and policy inference. The official OpenWAM checkout is
pinned to 1dcaeea76501f2431286b511284a671778645996 and is not modified.

Arena supplies the mobile protocol, EpisodeReader, tasks, environment and evaluation loop. This package does not
deploy cloud jobs or replace evaluation orchestration, success predicates or the public client.

## Action contract

Arm and hand actions are learned as deltas, torso and base actions as absolute values, both with min/max normalization
(`action_mode` `arm_hand_delta_torso_base_absolute`, export version 3). All 32 arm/hand actions subtract the same current
measured state. Inference adds this anchor back before returning absolute protocol commands. Data config, statistics,
caches and export metadata declare the representation, and combinations that do not match are rejected.

Default mobile is 66 joint axes plus base-frame measured/commanded vx,vy,wz; optional core has 66 axes. Definitions
come from the public EmbodimentSpec. Original H5 observation t pairs with commands t+1 through t+32. Shared
manifest end_rows are honored. Statistics only use train, never validation.

Three RGB views form the native 384x320 canvas. Training follows the official RoboDojo recipe with 5 epochs and
defaults to train-only color jitter 0.2 with online video encoding; preparation then builds only the text cache.
Frozen video caches require color_jitter=0 and remain available only through an explicit configuration.

## Environment and training

Run from the Arena root using the existing public launcher:

```bash
.venv/bin/python -m sharpa_bench.launch env openwam
.venv/bin/python -m sharpa_bench.launch train openwam --track mobile --gpus 8 --nodes 4 \
  --manifest /path/to/shared-manifest.json --data_root /path/to/episodes \
  --pretrained /path/to/OpenWAM-Alpha-Pretrain-Foundation-Model
```

Defaults are 5 epochs, batch16 per GPU, learning rate1e-4, warmup5% and weight decay0.01. Extra policy options go
after --. Like the released checkpoint, the core and mobile configs train on every manifest session without
validation (train_only); --no-train-only validates on the val split. ZeRO-2 fine-tuning needs at least four 80 GB
GPUs. The launcher chooses resources and snapshots code;
train.py consumes torchrun ranks directly. Dependencies use an independent uv environment.

The 80-to-69 boundary migration reinitializes only four interface tensors and strictly restores other compatible
weights. Full checkpoints retain optimizer and RNG state, publishing COMPLETE after every rank finishes. Resume
preserves topology, statistics, representation and schedule. ZIP mmap and serialized writes remain available.
No personal machine or output directory is a default; datasets, model assets and outputs stay outside Git.

## Export and serve

```bash
<policy-python> -m sharpa_policy_zoo.openwam.export_checkpoint \
  --run-dir /path/to/train --step <step> --out /path/to/export
<policy-python> -m sharpa_policy_zoo.openwam.policy_model --run-dir /path/to/export --port 8000
```

OpenWAMPolicyModel implements the public PolicyModel. SessionPolicyServer subclasses PolicyServer, shares one
model and isolates hello/reset/latest observations per connection. One inference executor preserves CUDA graph
thread affinity. Protocol requests are batched; model inference currently loops through the requested environments.
There is no fixed checkpoint step, task list or evaluation seed suite in this service.

The server returns all 32 predicted steps per request, as in the benchmark results.

## Tactile variants (deform3)

Two variants add the ten fingertip deform3 maps (TacMap XYZ codes, 60x60x3 uint8) as ten context tokens appended
after the proprioception token. Both start from the same foundation weights and recipe as the mobile policy; the
tokens are zero-initialized, so step 0 equals the mobile policy.

| `--tactile-encoder` | Encoder |
|---|---|
| `cnn` | Per-fingertip CNN (770,688 parameters), trained with the policy |
| `cnn_lingbot` | The same CNN plus a zero-initialized per-finger residual read from frozen LingBot-Touch Tiny |

Training appends the option after `--` (`cnn_lingbot` also needs `--lingbot-source <lingbot-touch checkout>` and
`--lingbot-bundle <Tiny bundle dir>`); tactile training requires online video. The export's `d01_config.json`
records the encoder in `tactile`, and the server then serves the `mobile_tactile` track: it validates frames against
that track and requires `tactile_deform3` for all ten fingertips. Joints, cameras and the 69-dimensional vectors are
those of `mobile`.

The frozen LingBot encoder is neither in the export nor in this repository. Hosts that serve `cnn_lingbot` set
`OPENWAM_LINGBOT_SOURCE` and `OPENWAM_LINGBOT_BUNDLE` to their own copies:

| Item | Source | Version | License |
|---|---|---|---|
| Inference code | https://github.com/Robbyant/lingbot-touch | commit `dec8025b212e7099b235cc2ef13a4921a7e59545` | Apache-2.0 |
| LingBot-Touch-Tiny (`config.json`, `encoder.pt`) | https://huggingface.co/robbyant/lingbot-touch-tiny (also ModelScope `Robbyant/lingbot-touch-tiny`) | `encoder.pt` sha256 `ddb8b435963348fff5b8a83bb48f995978dc8841d82f87be007c775bf5a88055`, checked on load | Apache-2.0 (gated download) |

`assets/deform3_geometry_v1.npz` (md5 `637dff194852a2b4693bb9921fd791a7`) holds the fingertip geometry. It is
computed from the fingertip maps in [`sharpa_d01/tactile/calibration`](../../sharpa_d01/tactile/README.md) (Apache-2.0).

## Validation boundaries

```bash
<cpu-python> -m pytest --confcutdir=sharpa_policy_zoo/openwam/tests_cpu sharpa_policy_zoo/openwam/tests_cpu -q
```

The LingBot checks in `tests_cpu/test_tactile.py` run when `OPENWAM_LINGBOT_SOURCE` and `OPENWAM_LINGBOT_BUNDLE`
are set, and the simulator comparison when `OPENWAM_TACTILE_H5` names a recording of the dataset.

CPU checks cover synthetic H5, train-only statistics, action encoding, manifest trimming, projection migration,
checkpoint/export fixtures and the public protocol. They do not establish real GPU training or task performance. The
GPU checks under test/ require explicitly supplied data and assets.
