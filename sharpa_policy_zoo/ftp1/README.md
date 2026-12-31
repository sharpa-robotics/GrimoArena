# FTP-1 on D01

FTP-1 (ftp1-policy, an openpi-based vision-tactile-action model with a SharpaWave tactile tokenizer) fine-tuned on the
D01 `mobile_tactile` track: three RGB cameras, the 69-D mobile joint state and each fingertip's TacMap grayscale
depth image. The official code is not copied here: `setup_env.sh` checks it out at
`89fa681d6c014cce28300946b7526db808e0b1c1` into `.upstream/` and applies a two-file D01 patch (in the script).

| File | Role |
| --- | --- |
| `setup_env.sh` | `.upstream/` + `.venv` (Python 3.11, torch 2.7.1 cu126, openpi editable, openpi's transformers patch) |
| `convert_dataset.py` | manifest split → FTP-1 zarr shards, `conversion.json` and `dataset_config.json` |
| `tacmap_to_sharpa_gray.py` | TacMap gray (60x60) → FTP-1's SharpaWave input (224x224), shared by conversion and serving |
| `train.sh` | `norm` (FTP-1's normalization statistics) and `train` (FTP-1's trainer, one copy per node) |
| `policy_model.py` | `FTP1PolicyModel`, batched serving through `PolicyServer` |

## Contract

- States and targets come from `EpisodeReader` on the mobile track, cut at the manifest's `end_rows`. Row t is
  paired with the commanded targets a[t+1 .. t+32], as for the other D01 policies. FTP-1 natively regresses future
  measured states; the D01 patch of `dataset_zarr.py` reads the `*_action` keys that `convert_dataset.py` writes.
- Layout in FTP-1's 120-D space: per arm block [wrist pose 9 = 0 | arm 7 | hand 32 FAAS slots, FTP-1 paper Table 7],
  right block at 0, left at 48, supplementary 105–115 = torso 5, neck 3, base velocity 3.
  `action_joint_rep=mix`: arm and hand targets relative to the current state, supplementary absolute.
  `FTP1PolicyModel` adds the state back and returns absolute ActionFrames.
- Cameras: head left eye, right wrist, left wrist, each openpi resize_with_pad to 224x224.
- Touch: per hand, 5 fingertip images (thumb..little, areas 0–4, left hand +24) through `to_unit_map` (x1.2, floor 0,
  back-projected onto the 240 calibration grid, INTER_AREA to 224), sensor `SharpaWave`. Fingertip force is not used.
- Normalization: FTP-1's per-domain z-score statistics of the D01 domain (`d01_grimo24_kd20`), stored with each
  checkpoint.

## Setup

```bash
bash sharpa_policy_zoo/ftp1/setup_env.sh
```

FTP-1 has no `train` entry in `registry.yaml`, so `sharpa_bench.launch env ftp1` does not build it; run the script
directly. The upstream lock names the Tsinghua PyPI mirror; the script changes it to PyPI. To download from another
mirror, set `SHARPA_BENCH_LOCK_MIRRORS` as described in [the policy zoo README](../README.md); the script reads it.
Every file is still checked against the lock's hashes.

Weights: `MJJJJ1064/ftp1_v0426_50kstep` (Hugging Face; the model, the SharpaWave tokenizer and the shared tactile
encoder all load from it). The PaliGemma tokenizer must be at `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`
(default `$SHARPA_BENCH_ROOT/pretrained/openpi_data`, with `~/sharpa_bench` as the default root). Copy it once from
`gs://big_vision/paligemma_tokenizer.model`; openpi's own download can hang. Copy the file itself: openpi rejects a symbolic link there.

## Training

```bash
PYTHONPATH=. sharpa_policy_zoo/ftp1/.venv/bin/python -m sharpa_policy_zoo.ftp1.convert_dataset \
  --manifest /path/to/grimo24_kd20_20261207/manifest.json --out /path/to/run/zarr --workers 48
export WORK_DIR=/path/to/run DATASET=/path/to/run/zarr WEIGHT=/path/to/ftp1_v0426_50kstep
bash sharpa_policy_zoo/ftp1/train.sh norm     # once, before training
bash sharpa_policy_zoo/ftp1/train.sh train    # on every node; a scheduler's WORLD_SIZE/RANK/MASTER_* are read
```

The D01 benchmark checkpoint (`grimo24_kd20_20261207`, all 2,400 sessions of its train split, 2,587,900 rows after
`end_rows`, 120 shards of 20 sessions) was trained with the defaults: 5 nodes x 8 A800, global batch 320,
5 epochs, warmup 500, peak LR 1e-4, cosine to 5e-6, AdamW (0.9, 0.95), bf16, torch.compile, from
`ftp1_v0426_50kstep`. This is FTP-1's UniVTAC post-training recipe with the batch scaled from 64 to 320 and the peak
LR from 5e-5 by the square root of that factor. Checkpoints (`checkpoints/ftp1/<exp>/<step>/`, about 23 GB each with
the optimizer) are written every 5,000 steps. Upstream behaviors kept as they are: the PyTorch trainer ignores
`--ema_decay`, the action expert always uses gradient checkpointing, and windows near an episode end are padded with
the last target without a mask.

Step directories are named by the index of the last step, so `STEPS=20` writes `19/`; serve it with
`--step 19`. For a short trial run, also lower `WARMUP` (default 500 steps), or the learning rate stays near zero.

## Serving

```bash
PYTHONPATH=. sharpa_policy_zoo/ftp1/.venv/bin/python -m sharpa_policy_zoo.ftp1.policy_model \
  --run_dir /path/to/run/checkpoints/ftp1/<exp> --step <step> --exec_horizon 16 --port 8000
```

`--run_dir` holds `<step>/` or `checkpoints/<step>/` (a bench run). Requests of up to `--max_batch` environments are
denoised together (10 flow-matching steps). One 48 GB 4090 serves a 10-environment Run.
