# sharpa_policy_zoo: policies of the D01 benchmark

Each policy implements `sharpa_policy_protocol.model.PolicyModel` and is served by `PolicyServer`. Arena connects to it
only through `sharpa_bench.bench_remote_policy.BenchRemotePolicy`. The interface is described in
[sharpa_policy_protocol](../sharpa_policy_protocol/README.md).

In the table, VLA means vision-language-action model and WAM means world action model. The name is the key in
`registry.yaml`, the `<policy>` argument of `sharpa_bench.launch` and the folder of the released checkpoint.

| Directory | Name | Policy | Environment | Training data |
| --- | --- | --- | --- | --- |
| `replay/` | `replay` | Replays the joint targets of one recording, to check the connection | Arena's `.venv` is enough | - |
| `act/` | `act` | ACT (PyTorch) | `act/pyproject.toml` | `EpisodeReader` reads the Platform H5 files directly |
| `dp/` | `dp` | Diffusion Policy (PyTorch, UNet version) | `dp/pyproject.toml`, same as ACT | Same as above |
| `pi0/` | `pi0` | π0 (PyTorch version of openpi) | `pi0/pyproject.toml`, openpi pinned at `c23745b` | Same as above |
| `pi05/` | `pi05` | π0.5: configurations and entry points for training and inference; model and training code come from `pi0/` | Shared with `pi0/` | Same as above |
| `gr00t_n17/` | `gr00t_n1_7` | GR00T N1.7 (NVIDIA Isaac-GR00T, Cosmos-Reason2-2B backbone) | `gr00t_n17/setup_env.sh`, Python 3.12, Isaac-GR00T pinned at the commit in the script | H5 converted to GR00T LeRobot v2.1 |
| `dm05/` | `dm05` | DM0.5 (Dexmal OpenDM, Gemma3 4B + 680M action expert) | `dm05/pyproject.toml`, OpenDM pinned at `fbab441` | `EpisodeReader` reads the Platform H5 files directly |
| `lingbot_vla/` | `lingbot_vla` | LingBot-VLA (Qwen2.5-VL-3B + action expert, flow matching), `core` / `mobile` tracks | `lingbot_vla/setup_env.sh`, Python 3.12, LingBot-VLA pinned at `4eb34b7` | `EpisodeReader` reads directly; samples go through LingBot-VLA's own `FeatureTransform` |
| `molmoact2/` | `molmoact2` | MolmoAct2 (Molmo2-ER 4B + action expert, flow matching), `core` / `mobile` tracks | `molmoact2/setup_env.sh`, Python 3.12, MolmoAct2 pinned at `6070080` | `EpisodeReader` reads directly; the data reaches MolmoAct2's own `LeRobotDatasetWrapper` as a LeRobot dataset |
| `fastwam/` | `fastwam` | FastWAM (WAM, Wan2.2-5B video model + action expert), `core` / `mobile` tracks | `fastwam/setup_env.sh`, FastWAM pinned at `7faa711` | `EpisodeReader` reads directly; VAE latents can be computed in advance |
| `phoenix_d01/` | `phoenix` | Phoenix-MWA (WAM), `mobile` track only | `phoenix_d01/pyproject.toml`, Python 3.10, Phoenix-MWA pinned at `ceaa571` | Same H5 files and manifest; `phoenix_d01.prepare` first writes the window index and the normalization statistics |
| `touchwam/` | `touchwam` | TouchWAM (Wan2.2-TI2V-5B video DiT + action DiT + tactile stream), `mobile_tactile` track only | `touchwam/setup_env.sh`, Python 3.10, TouchWAM pinned at `eda9ee6` | Joints are read by `EpisodeReader` and frozen to npy files (`prepare`); images and grayscale fingertip maps are read directly from H5 |
| `ftp1/` | `ftp1` | FTP-1 (vision-tactile-action model with the openpi structure and the SharpaWave tactile tokenizer), `mobile_tactile` track only | `ftp1/setup_env.sh`, Python 3.11, ftp1-policy pinned at `89fa681` with a D01 patch | `EpisodeReader` reads the joints, converted to FTP-1's zarr; touch uses the TacMap grayscale maps, see [ftp1/README.md](ftp1/README.md) |
| `openwam/` | `openwam` | OpenWAM (WAM, Wan2.2-5B video model + action expert), `core` / `mobile` tracks; the tactile variants `cnn` and `cnn_lingbot` serve the `mobile_tactile` track, see [openwam/README.md](openwam/README.md) | `openwam/setup_env.sh`, OpenWAM pinned at `1dcaeea` | `EpisodeReader` reads directly; video is encoded online with color jitter 0.2, and only the text is cached in advance |
| `internw0_delta/` | `internw0_delta` | InternW0-Δ (WAM, Wan2.2-5B video expert + ActionDiT + frozen RynnBrain1.1-2B), `core` / `mobile` tracks | `internw0_delta/setup_env.sh`, Python 3.11, InternW0-Delta pinned at `813b1d2` | `EpisodeReader` reads directly; VAE and VLM encode online with color jitter, and only the text is cached in advance |

RAX and ASPIRE have their native exploration and policy entry points in `rax/` and `aspire/`. Both methods select and
freeze a program in the development environment, and the program is then evaluated through the same Arena policy
protocol. For the commands and the runtime, see [how to use frozen programs](../sharpa_bench/agents/README.md).

Run every command from the **repository root** with `PYTHONPATH=.`, so that `sharpa_policy_protocol` and
`sharpa_policy_zoo` can be imported. Install the dependencies of a policy only in its own environment, not in Arena's
`.venv`.

## Quick start: run one policy with one command

`sharpa_bench.launch` builds the environment, trains and starts the server. `smoke` first builds the policy's own
environment, or reuses an existing one. It then trains a few steps on the first 2 sessions of the manifest and starts
the policy server. Last, it sends the first 60 rows of one recording to the server frame by frame and checks the
returned actions:

```bash
# Needs uv; Arena's .venv only runs the launcher
.venv/bin/python -m sharpa_bench.launch smoke pi0 --track core \
  --manifest /path/to/manifest.json --pretrained /path/to/pi0_base_pytorch
```

- **Work directory:** the default is `~/sharpa_bench`; set `SHARPA_BENCH_ROOT` to change it. For multi-node training it
  must be a directory that all nodes share. Environments are built in `envs/<policy>/<hash>/`, and training results go
  to `runs/<policy>/<run_id>/`. The result of the inference check is `smoke_offline_eval.json` in the run directory, and
  the server log is `logs/smoke_serve.log`.
- **Data:** write the manifest as in section 1. Add `--data_root` when the data is not at the location recorded in the
  manifest.
- **Weights:** download or convert them as in section 2 and pass them with `--pretrained`. Or put them in
  `<work directory>/pretrained/<pretrained name in registry.yaml>`, and no argument is needed. Some policies also read
  fixed locations. LingBot-VLA reads its Qwen directory from `<work directory>/pretrained/Qwen2.5-VL-3B-Instruct`, or
  from `-- --tokenizer <directory>` at the end of the command (arguments after `--` go unchanged to the training
  script). GR00T's Cosmos-Reason2-2B and MolmoAct2's Qwen3-4B tokenizer are read from the Hugging Face cache. When
  `<work directory>/pretrained/hf_home` exists, the launcher sets it as `HF_HOME` and runs offline. Otherwise the
  default cache is used and downloads are allowed. For ACT's ResNet18, see section 2.
- **GPUs:** the default number is `smoke.gpus` in `registry.yaml` (1 for ACT and DP, 4 for the others). Change it with
  `--gpus`.
- **Download sources:** the default for every policy is pypi.org and download.pytorch.org. If they are slow or cannot be
  reached, use mirrors, as described under [Download mirrors](#download-mirrors).

The arguments that shorten the training of each policy are under `smoke` in `registry.yaml`. MolmoAct2 has to export a
checkpoint before it can be served, so its smoke run only checks training. TouchWAM, OpenWAM and InternW0-Δ have no
`smoke` settings. Phoenix-MWA and FTP-1 are not trained by this launcher; see `phoenix_d01/README.md` and
`ftp1/README.md`. For a full training, replace `smoke` with `train`; section 3 describes the parameters.

To build only the environment, without training: `.venv/bin/python -m sharpa_bench.launch env <policy>`. This does not
work for `phoenix` and `ftp1`, which have no training command in `registry.yaml`; their READMEs describe the setup. The
unit tests
of FastWAM and Phoenix-MWA run in their own environments; the commands are in their READMEs.

### Download mirrors

`SHARPA_BENCH_LOCK_MIRRORS` holds `<original prefix>=<mirror prefix>` pairs, separated by spaces. The launcher replaces
the prefixes in its copy of `uv.lock`, and every file is still checked against the hash in the lock. For example, in
China:

```bash
export SHARPA_BENCH_LOCK_MIRRORS="https://files.pythonhosted.org/packages/=https://mirrors.aliyun.com/pypi/packages/ \
  https://download.pytorch.org/whl/=https://mirror.sjtu.edu.cn/pytorch-wheels/ \
  https://download-r2.pytorch.org/whl/=https://mirror.sjtu.edu.cn/pytorch-wheels/"
```

Only `sharpa_bench.launch` and `ftp1/setup_env.sh` read this variable. The other commands of section 2 download from the
addresses in `uv.lock`, so with mirrors build the environment with `launch env <policy>`. GR00T N1.7 and Phoenix-MWA have
no `uv.lock`: set `UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/` for GR00T N1.7 (uv) and `PIP_INDEX_URL` with
the same address for Phoenix-MWA (pip). Set `UV_DEFAULT_INDEX` for the other policies too when build dependencies must
come from a mirror.

## 1. Data and split

Training reads the Platform H5 files directly, without another format. Put the session directories on the training node:
one subdirectory per session with the H5 file and `meta.json`. The H5 file is named `recording.hdf5` in the public
dataset and `<session>.h5` in original recordings; both can be read. Then write the manifest, once for all policies.

The public dataset is on [Hugging Face](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena) (878 GB, one folder
per task). It comes with manifests, so you do not need to write one. The manifest in the root covers all tasks, and the
one in each task folder covers only that task. For your own data, write a manifest like this:

```bash
.venv/bin/python -m sharpa_policy_protocol.dataset \
  --root /path/to/sessions \
  --instruction "<task instruction>" \
  --val_fraction 0.1 --seed 0 --out /path/to/sessions/manifest.json
```

The `root` in the manifest is the absolute path at the time it was written. On another machine, point to the new
location with `--data_root` in the training and evaluation commands. A relative `root` is resolved from the directory of
the manifest. The `manifest.json` of the public dataset has `.` as its `root`, so use it where it is. If you copy it
elsewhere, add `--data_root <dataset directory>`. Only sessions with `finalized=true` in `meta.json` and `complete=1` in
the H5 file are used. FastWAM needs three more fields in `meta.json`: `recording_id`, a task id (`task_id`, or `id` in
`task`) and `success: true`. The public dataset has them; add them to your own recordings before training FastWAM.

## 2. Environments

```bash
bash sharpa_policy_zoo/act/setup_env.sh            # ACT
bash sharpa_policy_zoo/dp/setup_env.sh             # Diffusion Policy
bash sharpa_policy_zoo/pi0/setup_env.sh            # π0: uv sync + the transformers patch that openpi needs
bash sharpa_policy_zoo/dm05/setup_env.sh           # DM0.5: uv sync, torch 2.11 cu128 + transformers 5.3
bash sharpa_policy_zoo/lingbot_vla/setup_env.sh    # LingBot-VLA: checks out 4eb34b7 to .upstream/ + uv sync
bash sharpa_policy_zoo/molmoact2/setup_env.sh      # MolmoAct2: checks out 6070080 to .upstream/ + uv sync
bash sharpa_policy_zoo/fastwam/setup_env.sh        # FastWAM: checks out 7faa711 to .upstream/ + uv sync
bash sharpa_policy_zoo/openwam/setup_env.sh        # OpenWAM: checks out 1dcaeea to .upstream/ + uv sync
bash sharpa_policy_zoo/internw0_delta/setup_env.sh # InternW0-Δ: checks out 813b1d2 to .upstream/ + uv sync
bash sharpa_policy_zoo/touchwam/setup_env.sh       # TouchWAM: checks out eda9ee6 to .upstream/ + uv sync, torch 2.7.1 cu128 + DeepSpeed 0.18.9
bash sharpa_policy_zoo/ftp1/setup_env.sh           # FTP-1: checks out 89fa681 to .upstream/ + D01 patch + uv sync
```

The LingBot-VLA environment gives the same result as its own `install.sh`, which installs LeRobot v0.4.2 and then runs
`pip install -e .`, so that the package's versions override LeRobot's requirements. `pyproject.toml` does this with
`override-dependencies` (torch 2.8.0 cu128, torchvision 0.23.0, datasets 3.6.0, torchcodec 0.6.0, numpy 1.26.4). It also
limits pandas, numpydantic, contourpy and pyarrow to versions that still support NumPy 1. The package is installed from
`.upstream/` in editable mode, as in the official setup: `vision_models/` has no `__init__.py`, so a non-editable
install would miss these modules. `.upstream/` also holds the official training script `tasks/vla/train_lingbotvla.py`
and the real-robot recipe `configs/vla/real_load20000h.yaml`, which are not installed with the package. FlashAttention
uses the prebuilt wheel of release v2.8.3. If the download from GitHub is slow, store the wheel locally first and pass
it with `FLASH_ATTN_WHEEL=<wheel path>`.

LingBot-VLA needs two sets of weights, and neither needs conversion: `robbyant/lingbot-vla-4b` (about 16 GB) and
`Qwen/Qwen2.5-VL-3B-Instruct`. The official code reads the processor and the configuration from the second one. Its
directory name must contain `qwen`, otherwise the official training script does not load Qwen's image preprocessing.
Download the second one from Hugging Face or from ModelScope. If Hugging Face cannot be reached, set `HF_ENDPOINT` to
a mirror:

```bash
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir /path/to/Qwen2.5-VL-3B-Instruct
modelscope download --model Qwen/Qwen2.5-VL-3B-Instruct --local_dir /path/to/Qwen2.5-VL-3B-Instruct
```

The MolmoAct2 environment follows the installation in its `experiments/README.md`. The `experiments` package and its
bundled LeRobot 0.5.0 are both installed from `.upstream/` in editable mode, and `launch_scripts/` comes from the same
checkout. LeRobot keeps torch below 2.11, so the environment gets torch 2.10.0 cu128, transformers 5.x and numpy 2.2,
like the official one. There are only three differences from the official environment:

- Only the training extra is installed (`[train]`, without dev/serve and without LeRobot's libero/async).
- `debugpy` is added, because `train_lerobot.py` imports it without declaring it.
- omegaconf is kept below 2.4, because 2.4 rejects the defaults of fixed-length tuples in MolmoAct2's configuration. The
  commit that the official setup locks is older than 2.4.

MolmoAct2 does not use flash-attn.

MolmoAct2 needs the weights `allenai/MolmoAct2` (Hugging Face format, about 21 GB, no conversion) and the
`Qwen/Qwen3-4B` tokenizer in the Hugging Face cache. The official training code loads the tokenizer by this name; only
the tokenizer files are needed, about 11 MB. If a training node cannot reach huggingface.co, first download the
tokenizer to `HF_HOME` from a mirror and then train with `HF_HUB_OFFLINE=1`. The released MolmoAct2 checkpoint was
trained with a cache that lacked `tokenizer.json` and `tokenizer_config.json` (base vocabulary 151644, without Qwen's 25
special tokens). Inference uses the tokenizer in the export directory, so training and inference agree. The command
below downloads the full tokenizer, as in the official setup:

```bash
hf download Qwen/Qwen3-4B tokenizer.json tokenizer_config.json vocab.json merges.txt config.json generation_config.json
```

The MolmoAct2 launcher checks TorchCodec before it starts, which needs the shared libraries of FFmpeg 4–7 on the system
(same as GR00T). This video reader is only for VLM video data and is not used for robot data. On a machine without
FFmpeg, set `"frame_loading_backend": "av"` in the run configuration to skip the check. With FFmpeg 4
(`libavcodec.so.58`) installed, the check passes.

The first ACT training downloads the ImageNet weights of ResNet18 from torchvision (`resnet18-f37072fd.pth`). The
launcher sets `TORCH_HOME` to `<work directory>/pretrained/torch_home`. On an offline node, put the file in
`<work directory>/pretrained/torch_home/hub/checkpoints/` first (without the launcher: `$TORCH_HOME/hub/checkpoints/`,
by default `~/.cache/torch/hub/checkpoints/`). If the download cannot connect, training stays at `Downloading: ...`.

π0 needs the JAX version of `pi0_base` converted to PyTorch weights, once:

```bash
bash sharpa_policy_zoo/pi0/convert_base_weights.sh /path/to/pi0_base /path/to/pi0_base_pytorch
```

Download the JAX weights from openpi's public storage. With `gsutil`, run
`gsutil -m cp -r gs://openpi-assets/checkpoints/pi0_base /path/to/` (`pi05_base` for π0.5). Without it, the same objects
are at `https://storage.googleapis.com/openpi-assets/checkpoints/pi0_base/...`. The script uses the Python of
`pi0/.venv` by default. With an environment built by `launch env pi0`, first set
`PYTHON=<root>/envs/pi0/<hash>/project/.venv/bin/python`. The conversion runs on the CPU (the script sets
`JAX_PLATFORMS=cpu` by default) and its peak memory is over 32 GB.

The first argument is the directory that contains `params/`. The state and action of D01 have 66 dimensions, and the
model width is 72. The shapes of `state_proj`, `action_in_proj` and `action_out_proj` differ from the pretrained
weights, so these layers are initialized anew. All other weights are loaded.

DM0.5 needs no conversion. Download `Dexmal/DM05` from Hugging Face (about 11.7 GB, no login needed):

```bash
# With an environment built by launch env dm05, hf is at <root>/envs/dm05/<hash>/project/.venv/bin/hf
sharpa_policy_zoo/dm05/.venv/bin/hf download Dexmal/DM05 --local-dir /path/to/DM05 --exclude replay.mp4
```

**Memory:** the π0 and π0.5 conversion reads the checkpoint into memory as float32 and then creates the PyTorch copy, so
its peak is over 32 GB. Convert on a training server, not on a workstation with 32 GB of memory. Training and inference
build the model and load the weights directly on the GPU, without a 13 GB float32 copy in host memory.

GR00T N1.7 uses its own Python 3.12 environment (torch 2.9 cu128, transformers 4.57.3).

```bash
# Built in gr00t_n17/.venv by default, with Isaac-GR00T cloned to gr00t_n17/Isaac-GR00T; FLASH_ATTN_WHEEL can name a prebuilt flash-attn wheel
bash sharpa_policy_zoo/gr00t_n17/setup_env.sh [venv directory] [Isaac-GR00T directory]
```

Video is decoded with torchcodec, which needs the shared libraries of FFmpeg 4–7 on the system (Ubuntu 22.04:
`apt-get install libavcodec58 libavformat58 libavutil56 libswscale5 libswresample3 libavdevice58 libavfilter7`). The
base weights `nvidia/GR00T-N1.7-3B` can be downloaded publicly. The backbone `nvidia/Cosmos-Reason2-2B` is a gated
repository. GR00T loads it by this name, so the cache in `HF_HOME` must hold the complete repository. Set
`HF_HUB_OFFLINE=1` once the cache is complete. transformers 4.57 still queries the Hub when it loads this tokenizer
offline. `gr00t_n17/hub_offline.py` skips that query when offline, and both the training configuration and the inference
entry point call it.

### Pretrained weights

All fine-tuning starts from public weights. This repository and the released checkpoints do not redistribute them.
Download them from the sources below; the license on the model page applies. The release contains only checkpoints that
we trained on D01 data. Their license is CC BY-NC 4.0 (non-commercial), and the terms of the starting weights in the
table apply too. The released TouchWAM checkpoint includes the tactile encoder that inference needs.

| Model | Starting weights | Download | License |
|---|---|---|---|
| ACT | ResNet-18 ImageNet (torchvision `IMAGENET1K_V1`) | Downloaded by torchvision | BSD-3 |
| DP | None, random initialization | – | – |
| π0 / π0.5 | openpi `pi0_base` / `pi05_base` | `gs://openpi-assets/checkpoints/`, converted to PyTorch with `pi0/convert_base_weights.sh` and `pi05/convert_base_weights.sh` | Gemma Terms of Use |
| GR00T N1.7 | `nvidia/GR00T-N1.7-3B`, backbone `nvidia/Cosmos-Reason2-2B` | Hugging Face; Cosmos is gated: accept its terms first, then download with a token | NVIDIA Open Model License |
| DM0.5 | `Dexmal/DM05` | Hugging Face | Gemma |
| LingBot-VLA | `robbyant/lingbot-vla-4b`, `Qwen/Qwen2.5-VL-3B-Instruct` | Hugging Face or ModelScope | Apache-2.0; Qwen: Qwen Research License (non-commercial) |
| MolmoAct2 | `allenai/MolmoAct2`, tokenizer of `Qwen/Qwen3-4B` | Hugging Face | Apache-2.0 |
| FastWAM | `Wan-AI/Wan2.2-TI2V-5B`, umt5 tokenizer of `Wan-AI/Wan2.1-T2V-1.3B`; `prepare` creates the ActionDiT from Wan by interpolation | Hugging Face or ModelScope | Apache-2.0 |
| Phoenix-MWA | `AnyverseDynamics/Phoenix-Pretrain`, `AnyverseDynamics/Phoenix-Encoders` (csvae, dino110k), Wan2.2-TI2V-5B, Wan VAE and umt5 converted by DiffSynth | Hugging Face; `DiffSynth-Studio/Wan-Series-Converted-Safetensors` from ModelScope | Phoenix-Pretrain includes `LICENSES/Apache-2.0.txt` (its model card names no license); dino110k: DINOv3 License; Wan: Apache-2.0 |
| OpenWAM | `OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model`; the `cnn_lingbot` variant also needs `robbyant/lingbot-touch-tiny` | Hugging Face | Apache-2.0 |
| TouchWAM | `PHANES-AI/TouchWAM-Pretrain` | Hugging Face | CC BY-NC 4.0 on the model page (the pinned `eda9ee6` includes Apache-2.0) |
| FTP-1 | `MJJJJ1064/ftp1_v0426_50kstep` (ModelScope `michaelyuancb/ftp1_v0426_50kstep`), PaliGemma tokenizer | Hugging Face or ModelScope; tokenizer from `gs://big_vision/paligemma_tokenizer.model` | Not stated; pretrained from π0.5, so treated under the Gemma terms |
| InternW0-Δ | `InternRobotics/InternW0-Delta-Base`, `Alibaba-DAMO-Academy/RynnBrain1.1-2B`, Wan VAE and umt5 converted by DiffSynth | Hugging Face; DiffSynth files from ModelScope | Apache-2.0 |

## 3. Training

The commands below run on one node with 8 GPUs unless they say otherwise. To train on several nodes, such as 4 nodes × 8
A800 GPUs, run the command once on every node with its node rank (0–3) and the address of node 0 as the master. The
TouchWAM command below shows these arguments.

```bash
# ACT: one GPU is enough; --batch_size is the global batch, split across GPUs; --epochs sets the length (each epoch takes one random row of every session)
PYTHONPATH=. sharpa_policy_zoo/act/.venv/bin/torchrun --standalone --nproc_per_node 1 \
  -m sharpa_policy_zoo.act.train --manifest <T01.json> --out runs/act_T01 --track mobile
```

ACT's default parameters follow XPolicyLab's recipe: action chunks of 50 steps, global batch 16, 6000 epochs, constant
learning rate 1e-5, KL weight 10, fp32. The state is the joint state. The `mobile` track adds the 3-D measured base
velocity, and `mobile_tactile` adds the 60-D fingertip force and torque (normalized, then clipped at ±5σ). The actions
are absolute joint targets, and the `mobile` track adds the 3-D base velocity command. Action chunks near the end of an
episode are padded and masked. The 3 images are 480×640. The ACT entry of the leaderboard trains one model per task
(`sharpa_bench/train_grimo24_kd20.sh act`, with the `T01.json` … `T24.json` written by `grimo24_kd20_manifests`).
Inference uses the temporal aggregation of the ACT paper by default, with one inference per step. With
`--no-temporal_agg` it instead executes `--exec_horizon` steps (default 25) before the next inference, like π0.

Diffusion Policy (one node, 8 GPUs):

```bash
PYTHONPATH=. sharpa_policy_zoo/dp/.venv/bin/torchrun --standalone --nproc_per_node 8 \
  -m sharpa_policy_zoo.dp.train --manifest /path/to/manifest.json --out runs/dp_core --track core
```

The state of Diffusion Policy is the same as π0's (touch on the `mobile_tactile` track is also clipped at ±5σ). The
actions are 66-D absolute joint targets, as in the original Diffusion Policy and in XPolicyLab, followed on the mobile
tracks by the 3-D base velocity command. The model and its hyperparameters come from XPolicyLab's `robot_dp.yaml`:

- The condition is the 3 images and the state of the last 3 steps (the current step and the 2 before it). Each camera
  has its own ResNet18 with GroupNorm (random initialization). Images are resized by area to 320×240, mapped to [-1, 1]
  and then normalized with the ImageNet statistics.
- A 1D conditional UNet (channels 256/512/1024, FiLM conditioning) denoises joint targets of 16 steps, starting at the
  earliest observation step. It uses DDPM with 100 steps and a cosine noise schedule, and predicts the noise. Each
  dimension of the joint targets is mapped to [-1, 1] by its minimum and maximum in the training set.
- It does not use deltas relative to the current state as π0 does. D01's torso has no gravity feedforward, so in steady
  state the measured position is below the command by an amount that depends on the pose (about 0.03 rad for
  `lower_body_joint_1` at 0.55 rad). DP starts every inference from the current state, so this offset would accumulate:
  with deltas, the upper body turns away from the table after about 5 seconds. `--action_mode delta` trains the delta
  version.
- At inference it executes the 8 steps after the current one and then infers again. At the start of an episode, when
  fewer than 3 steps exist, the first frame fills the gap.
- Global batch 128, split across GPUs; AdamW 1e-4, warmup of 500 steps, then cosine decay to 0; EMA (power 0.75), and
  the checkpoint stores the EMA weights; fp32. These defaults are the settings of the DP entry on the leaderboard, which
  trains one model per task (`sharpa_bench/train_grimo24_kd20.sh dp`).

The training settings of π0 are in a run configuration JSON with the fields of `d01_policy.Pi0RunConfig`. Without
`--run_config`, its defaults apply: H=50, global batch 256, 60k steps, warmup 1k, learning rate 2.5e-5 with cosine decay
to 2.5e-6, EMA 0.99, and only rows with a complete action chunk as training starts. Weights, gradients, optimizer state
and EMA are float32, and the forward pass runs under bfloat16 autocast. The configuration of each track is
`pi0/configs/{core,mobile,mobile_tactile}.json`. These files also predict the torso as absolute targets
(`absolute_parts`) and end the learning rate decay at step 30k. They differ only in `track` and `model_state_dim`:

| Track | State | `model_state_dim` | Action |
| --- | --- | --- | --- |
| `core` (default) | 66-D joints | 72 | 58-D arm and hand joint delta + 8-D absolute torso target, zero-padded to 72 |
| `mobile` | 66-D joints + 3-D base velocity | 72 | Same as `core` + 3-D base velocity command, zero-padded to 72 |
| `mobile_tactile` | Same as `mobile` + 60-D fingertip force and torque | 136 | Same as `mobile` |

With touch, only `state_proj` gets wider. The action head and the loss stay the same, so touch is the only difference
between `mobile` and `mobile_tactile`. The normalized touch values are clipped at ±5σ.

The configurations and entry points of π0.5 are in `pi05/`: `pi05/configs/{core,mobile,mobile_tactile}.json`,
`sharpa_policy_zoo.pi05.train` for training and `sharpa_policy_zoo.pi05.policy_model` for serving. Both entry points
reuse the arguments, environment and training code of `pi0/` and check that the run configuration contains
`"pi05": true`. The pretrained weights are the PyTorch version of `pi05_base`, converted by
`pi05/convert_base_weights.sh`. π0.5 has no `state_proj`. The state is normalized by quantiles, clipped to [-1, 1],
discretized into 256 bins and written into the prompt, so `max_token_len` must hold the whole state. Measured: about 270
tokens for `core` and about 400 with the 60-D touch. The configurations use 320 for `core` / `mobile` and 480 for
`mobile_tactile`. Actions and images are the same as for π0, and the actions are also normalized by quantiles.

The configurations and entry points of DM0.5 are in `dm05/`: `dm05/configs/{core,mobile,mobile_tactile}.json` with the
fields of `d01_policy.Dm05RunConfig`, `sharpa_policy_zoo.dm05.train` for training and
`sharpa_policy_zoo.dm05.policy_model` for serving.

- Inputs and outputs are the same as for π0: three images (zero-padded to a square, then resized to 448×448), the 66-D
  joint state (the mobile tracks add the 3-D base velocity, and `mobile_tactile` also the 60-D touch), and actions as in
  the π0 table, with action chunks of H = 50.
- As in π0.5, the state is normalized by quantiles, clipped to [-1, 1], discretized into 256 bins and written into the
  prompt. `model_max_length` must hold 256 tokens for each of the three images plus the whole state. Measured: about
  1100 tokens for `core` and about 1340 with the 60-D touch. The configurations use 1216 for `core` / `mobile` and 1408
  for `mobile_tactile`.
- The action projections of the pretrained model, `action_in_proj` / `action_out_proj`, have 32 dimensions. They are
  initialized anew at the configured `action_dim` (72). All other weights are loaded.
- Training uses OpenDM's trainer (Hugging Face Trainer, with FSDP `shard_grad_op` on several GPUs). By default it keeps
  the `fp32_mixed` precision policy of the released weights: float32 weights and optimizer state, bfloat16 computation.
  The optimizer is OpenDM's `muon_adamw`. The learning rate is 4e-5, as in OpenDM's RoboTwin 2.0 recipe, with a warmup
  of 1k and cosine decay to one tenth.
- All attention uses SDPA, without flash-attn.

```bash
# DM0.5: one node, 8 GPUs; --pretrained is the downloaded DM05 directory
PYTHONPATH=. sharpa_policy_zoo/dm05/.venv/bin/torchrun --standalone --nproc_per_node 8 \
  -m sharpa_policy_zoo.dm05.train --run_config sharpa_policy_zoo/dm05/configs/core.json \
  --manifest /path/to/manifest.json --run_dir runs/dm05_core --pretrained /path/to/DM05
# Continue from the latest checkpoint after an interruption
PYTHONPATH=. sharpa_policy_zoo/dm05/.venv/bin/torchrun --standalone --nproc_per_node 8 \
  -m sharpa_policy_zoo.dm05.train --resume --manifest /path/to/manifest.json --run_dir runs/dm05_core
```

The benchmark's DM0.5 model is trained on the GrimoArena demonstrations (`mobile` track, 5 epochs) with
`dm05/configs/mobile_kd20_5ep.json`: global batch 256 on 16 × A800, 16 per GPU, without gradient accumulation, about 7.3
seconds per step (including checkpoint saving). With only 8 GPUs, set `max_device_batch_size` to 8 (8 per GPU, 4
accumulation steps), about 14.3 seconds per step.

```bash
# π0: one node, 8 GPUs; command line arguments (--steps, --batch_size and others) override the configuration
PYTHONPATH=. sharpa_policy_zoo/pi0/.venv/bin/torchrun --standalone --nproc_per_node 8 \
  -m sharpa_policy_zoo.pi0.train --run_config sharpa_policy_zoo/pi0/configs/core.json \
  --manifest /path/to/manifest.json --run_dir runs/pi0_core --pretrained /path/to/pi0_base_pytorch
# Continue from the latest checkpoint after an interruption (the data order restarts at the beginning of that epoch)
PYTHONPATH=. sharpa_policy_zoo/pi0/.venv/bin/torchrun --standalone --nproc_per_node 8 \
  -m sharpa_policy_zoo.pi0.train --resume --manifest /path/to/manifest.json --run_dir runs/pi0_core
# π0.5: same arguments, with the entry point, configuration and pretrained weights of pi05
PYTHONPATH=. sharpa_policy_zoo/pi0/.venv/bin/torchrun --standalone --nproc_per_node 8 \
  -m sharpa_policy_zoo.pi05.train --run_config sharpa_policy_zoo/pi05/configs/core.json \
  --manifest /path/to/manifest.json --run_dir runs/pi05_core --pretrained /path/to/pi05_base_pytorch
```

The benchmark's π0 and π0.5 models are trained on the GrimoArena demonstrations (`mobile` track, 5 epochs) with
`pi0/configs/mobile_kd20_5ep.json` and `pi05/configs/mobile_kd20_5ep.json` and the same commands: global batch 256 (4
nodes × 8 A800 GPUs, 8 per GPU). After a warmup of 1000 steps, the learning rate follows a cosine decay from 2.5e-5 to
2.5e-6 at the last step.

GR00T N1.7 first converts the training sessions to a GR00T LeRobot v2.1 dataset and then fine-tunes with Isaac-GR00T's
`launch_finetune.py`:

```bash
# Convert the train sessions of the manifest into a dataset and write GR00T's normalization statistics
PYTHONPATH=. sharpa_policy_zoo/gr00t_n17/.venv/bin/python -m sharpa_policy_zoo.gr00t_n17.convert_dataset \
  --manifest /path/to/manifest.json --track core --out datasets/gr00t_core \
  --gr00t_src sharpa_policy_zoo/gr00t_n17/Isaac-GR00T
# One node, 8 GPUs; GLOBAL_BATCH_SIZE, MAX_STEPS and SAVE_STEPS override the defaults 640, 100000 and 10000
PYTHONPATH=$PWD GR00T_SRC=$PWD/sharpa_policy_zoo/gr00t_n17/Isaac-GR00T HF_HUB_OFFLINE=1 \
  PATH=$PWD/sharpa_policy_zoo/gr00t_n17/.venv/bin:$PATH \
  bash sharpa_policy_zoo/gr00t_n17/train.sh core datasets/gr00t_core /path/to/GR00T-N1.7-3B runs/gr00t_core
```

Inputs and outputs are the same as for π0, expressed in GR00T's way:

- Frame t of the dataset is the observation in row t of the H5 file, and its action is the joint targets of row t+1, the
  same alignment as π0. The last row has no following action and is dropped.
- The state keys are the joint groups (the mobile tracks add the base velocity), and `mobile_tactile` adds `tactile`
  (60-D). The action keys are the 5 joint groups (the mobile tracks add the base velocity command). Arms and hands are
  `RELATIVE` (deltas from the current state), and torso and base velocity are absolute. H = 16. The server executes the
  first 8 steps by default and then infers again.
- Joints use GR00T's default quantile normalization. Fingertip contact is rare, so the 1% and 99% quantiles of most
  tactile channels are equal, and GR00T would normalize them to 0. Touch therefore uses mean and standard deviation. The
  conversion clips the raw touch values at the training mean ±5σ and stores the mean and standard deviation from before
  the clipping in `meta/stats.json`. The normalized touch then lies in [-5, 5], as for π0. The statistics are also saved
  as `tactile_norm.json`. Training copies this file next to the checkpoint directories, and the policy server clips with
  it.
- The 3 images are padded with black to 4:3 around the center, resized to 240×320 and stored as H.264 (CRF 18). GR00T
  stacks the images of one sample into one tensor, so their sizes must be equal. The padding is the same as π0's
  resize-with-pad.
- Training follows `examples/finetune.sh` of Isaac-GR00T: the VLM is frozen, and only the projections and the DiT action
  head are trained. Learning rate 1e-4, warmup 5%, cosine decay, color jitter, and `state_dropout_prob` 0.2 on every
  track (it drops touch together with the state). By default `train.sh` uses global batch 640 × 100k steps, saves a
  checkpoint every 10k steps and keeps at most 10.
- The benchmark's GR00T model is trained on the GrimoArena demonstrations (`mobile` track, 5 epochs) with full
  fine-tuning: `GLOBAL_BATCH_SIZE=64`, `MAX_STEPS` set to the steps of 5 epochs, and `--tune_llm --tune_visual` appended
  to `train.sh`. Everything else is unchanged.

LingBot-VLA uses its own training script and real-robot recipe (`real_load20000h.yaml`). `train.py` does only two
things. Rank 0 writes the run settings, the manifest, D01's robot config, the normalization statistics and the training
configuration to the run directory. Every rank then runs `.upstream/tasks/vla/train_lingbotvla.py`, with its LeRobot
dataset replaced by `D01VLADataset`, which reads the H5 files. FSDP2, the optimizer, the learning rate and the
checkpoints are all official code. Start it with torchrun, also on a single GPU:

```bash
# One node, 8 GPUs (measured on A800 80GB); --global_batch_size, --max_steps and others override the configuration; gradient accumulation follows from the number of GPUs and keeps the global batch at 256
PYTHONPATH=. sharpa_policy_zoo/lingbot_vla/.venv/bin/torchrun --standalone --nproc_per_node 8 \
  -m sharpa_policy_zoo.lingbot_vla.train --run_config sharpa_policy_zoo/lingbot_vla/configs/core.json \
  --manifest /path/to/manifest.json --run_dir runs/lingbot_vla_core \
  --pretrained /path/to/lingbot-vla-4b --tokenizer /path/to/Qwen2.5-VL-3B-Instruct
# Continue from the latest checkpoint after an interruption (the official enable_resume)
PYTHONPATH=. sharpa_policy_zoo/lingbot_vla/.venv/bin/torchrun --standalone --nproc_per_node 8 \
  -m sharpa_policy_zoo.lingbot_vla.train --resume --run_dir runs/lingbot_vla_core
```

LingBot-VLA's settings follow the official recipe and differ from the conventions of the π0 family:

- Unified joint layout: state and action are 75 wide, and D01 uses the first 68 (71 on the `mobile` track). arm [0:14]
  holds the 7 joints of the left and right arm, aligned with the 7-axis dual arms of the pretraining. effector [14:16]
  stays empty and is masked in the loss, because D01 has no gripper. hand [16:60] holds the 22 joints of each hand.
  torso [60:68] holds the 5 lower body and 3 neck joints, and on `mobile` the base velocity is in [68:71]. The
  projections load the pretrained weights directly, and no layer is initialized anew.
- The pretraining uses only the first 16 dimensions of the unified layout. In `lingbot-vla-4b`, the weight norms of
  `state_proj`, `action_in_proj` and `action_out_proj` on [0:16] are 3–17 times those on [16:75], and [60:75] is almost
  at its initialization. The projections of D01's hands ([16:60]) and torso ([60:68]) are therefore learned from
  scratch. In an overfitting test (2 sessions, 1000 steps) the offline error of the arms fell to 1/6 of the baseline,
  while the hands and torso were still worse than holding still. Look at the results per part (`mae_rad_by_part` of
  `offline_eval`).
- Actions: arms and hands are deltas from the current state (the official advice for joint positions of a real robot is
  `subtract_state: True`); torso and base velocity are absolute. The mean and standard deviation of the deltas are
  computed separately for each of the 50 time steps, as in the official `scripts/compute_norm.py`, with its
  `RunningStats`. State and action use meanstd normalization without clipping. Inference adds the deltas to the current
  state and returns absolute joint targets.
- Action chunks have H = 50 (the pretraining length). Inference executes the first 25 steps (`--use_length 25` of the
  official real-robot deployment), with 10 denoising steps, bfloat16 weights and eager attention, the same as the
  official `deploy/lingbot_vla_policy.py`.
- Images: 3 views (head, left wrist, right wrist, which are `camera_top`, `camera_wrist_left` and `camera_wrist_right`
  in the recipe), stretched to 224×224 without augmentation. Training and inference use the same torchvision `Resize`.
  The official inference uses PIL bilinear resizing, which differs slightly from its own training; here both use the
  training method.
- Training: one constant learning rate of 5e-5 for all parameters; AdamW (0.9, 0.95) without weight decay; gradient
  clipping 1.0; global batch 256; 40k steps; full fine-tuning including the ViT; the action expert stays float32; no
  EMA. The official micro batch of 32 per GPU runs out of memory on an A800 80GB, above 79 GB in the first forward pass.
  Here each GPU takes 16 with 2 accumulation steps and the same global batch. The peak is about 53 GB per GPU, and 8
  GPUs take about 2.3 seconds per step (about 27 hours for 40k steps, plus about 4 minutes for the first compilation).
- Samples: every row with a following action is a training sample. Steps past the end of the episode repeat the last
  target, as LeRobot does for the official data (the official loss does not mask these steps either). When a sample
  fails, the official dataset picks another one at random, up to 200 times; `D01VLADataset` raises the error.
- In the simulation data the joint targets are far from the current state (the median of the per-row maximum is about
  0.15 rad), while the standard deviation in the first steps of a chunk is only about 7e-3. At the start of an episode
  and during fast motion, the normalized deltas can therefore reach 10–20. This is a property of the data. The official
  recipe does not clip, and neither does this one.

MolmoAct2 uses its own launcher `launch_scripts/train_lerobot.py` and the full fine-tuning parameters of
`experiments/README.md`. In `train.py`, rank 0 writes the run settings, the manifest and the data source file (episode
lengths, instructions, normalization statistics) to the run directory. Every rank registers D01's mixture, passes the
training sessions to MolmoAct2 as a LeRobot dataset and calls the official launcher. Samples are assembled by the
official `LeRobotDatasetWrapper.get` (camera order, normalization, discrete state, setup/control text, padding).
Optimization, FSDP2 and checkpoints are also official code. Start it with torchrun:

```bash
# One node, 8 GPUs; --max_duration, --global_batch_size and others override the configuration; with fewer GPUs the official trainer keeps the global batch at 64 by gradient accumulation
PYTHONPATH=. HF_HUB_OFFLINE=1 sharpa_policy_zoo/molmoact2/.venv/bin/torchrun --standalone --nproc_per_node 8 \
  -m sharpa_policy_zoo.molmoact2.train --run_config sharpa_policy_zoo/molmoact2/configs/core.json \
  --manifest /path/to/manifest.json --run_dir runs/molmoact2_core --pretrained /path/to/MolmoAct2
# Continue from the latest checkpoint after an interruption (the official allow_resume)
PYTHONPATH=. HF_HUB_OFFLINE=1 sharpa_policy_zoo/molmoact2/.venv/bin/torchrun --standalone --nproc_per_node 8 \
  -m sharpa_policy_zoo.molmoact2.train --resume --run_dir runs/molmoact2_core
```

How the H5 files are connected: MolmoAct2 assembles samples only through `LeRobotDataset`, which reads the frames, and
`LeRobotDatasetMetadata`, which reads fps, features and `meta/stats.json`. `data.install_h5_source` replaces only these
two classes with `H5LeRobotDataset` and `H5LeRobotMetadata`, which read H5, and only for this run's repo id
(`sharpa/d01_core` on `core`). The frame format is the same as LeRobot's. Frame t is the observation in row t of the H5
file, and `action` is the joint targets of row t+1 (the same as the GR00T conversion). Chunks that pass the end of an
episode repeat the last frame and mark it in `action_is_pad`. Images are float CHW tensors in [0, 1]. MolmoAct2's
DataLoader workers start with spawn, so classes replaced in the main process do not reach them. Each serialized
`LeRobotDatasetWrapper` therefore carries a mark: a worker that deserializes it first makes the same replacement and
then reopens the dataset. No official file is changed.

MolmoAct2's settings follow the official ones and differ from the conventions of the π0 family:

- Joint order: the state and action vectors of MolmoAct2 are ordered left arm, right arm, left hand, right hand, torso
  (`data.PART_ORDER`), and inference changes them back to the benchmark's order. In the output layer of the action
  expert of `allenai/MolmoAct2`, only the first 14 dimensions are trained (dual-arm YAM; the weights of dimensions 14–31
  are all 0, and the added dimensions 32–65 are initialized randomly). In the benchmark's order the right arm would fall
  on untrained dimensions. With both arms first, both 7-DoF arms use pretrained outputs. The official code does not
  prescribe an order for the action vector.
- New tag `sharpa_d01_core` (`sharpa_d01_mobile` on `mobile`), because the official code asks for a new tag for a new
  robot. The state is the 66-D joint positions. In the actions, arms and hands are deltas from the current state
  (`relative_parts`) and the torso is absolute. `control_mode` says so in the prompt. Without `relative_parts` all
  actions are absolute and `control_mode` is `absolute joint pose`, which occurs in the pretraining. The `mobile` track
  adds the 3-D base velocity to state and action. The state is normalized by q01/q99, discretized into 256 bins and
  written into the prompt. `setup_type` describes the structure of D01. With `action_dim=66` (69 on `mobile`), the
  official checkpoint loader widens the 32-D input and output layers of the action expert: the first 32 columns are
  copied from the pretrained weights and the rest are initialized anew. All other weights are loaded.
- Action chunks have H = 30 (the same as the YAM and SO-100 tags, at 30 Hz). Inference executes the first 25 steps, with
  10 flow matching steps.
- Images: 3 views in the order head, left wrist, right wrist (YAM's top, left, right). The original images go directly
  into MolmoAct2's preprocessing (resized to 378) without being reduced first. `img_aug=full` and no shuffling of the
  camera order are official defaults.
- Training: separate learning rates of 1e-5 for the LLM, 5e-6 for the ViT, 5e-6 for the connector and 5e-5 for the
  action expert, each with a warmup of 200 steps and cosine decay to 0.1 times; AdamW (0.9, 0.95), eps 1e-6, without
  weight decay; gradient clipping 1.0; amp_bf16; FSDP2; global batch 64; 50k steps. The official README uses 2 per GPU;
  the default here is 8 per GPU, so 8 GPUs need no gradient accumulation. The trainer normalizes the loss by the global
  batch, so the result is the same. On an A800, 2 per GPU takes about 5.0 seconds per step and 15 GB of memory, and 8
  per GPU takes about 2.9 seconds per step and 19 GB, about 40 hours for 50k steps. No packing
  (`--packing=false --dynamic_seq_len=true`); 1 flow time step per sample (`num_flow_timesteps`; the paper fine-tunes
  with 8); full fine-tuning (VLM, ViT, connector, LM head, action expert); no EMA; no Weights & Biases (`--wandb=null`).
- Normalization: q01/q99 are mapped to [-1, 1] and clipped, as in the official code. **The only numerical difference
  from the official code is how the quantiles are computed.** When LeRobot computes the statistics of a converted
  dataset, a quantile is the average of the per-episode quantiles, weighted by the number of frames. On a set of 105 D01
  recordings, the median width of the resulting q01–q99 range is only 0.77 times the true range over all frames, and
  only 0.09 times in the narrowest dimension. 17.4% of the action values in the training targets would be clipped to ±1
  (1.9% with the true quantiles). Inference would also be limited to this range after denormalization, so joints could
  not reach positions near the edge. The default is therefore the true quantiles over all frames
  (`"quantiles": "exact"`). Mean, standard deviation, minimum and maximum are still LeRobot's. `"quantiles": "lerobot"`
  reproduces the numbers after a conversion to LeRobot exactly.
- Samples: every row with a following action is a training sample, as in LeRobot. Writing the data source file reads all
  H5 files once, about 4 minutes for 105 sessions on a mounted object store. The other ranks wait meanwhile.

TouchWAM uses its own trainer (`scripts/train.py`, DeepSpeed ZeRO-2) and the Bench2Dex phase-2 fine-tuning recipe,
without any change to the TouchWAM repository. Run `prepare` once for each run. It freezes the joint states and targets
of the manifest to `prepared/` with `EpisodeReader` (CPU) and fits the normalization statistics. It then builds the text
cache `text_cache/` of the training instructions with TouchWAM-Pretrain's UMT5 (one GPU). `train.py` registers the D01
dataset (`data.py`) on every rank, puts `configs/mobile_tactile.yaml` on top of TouchWAM's `touchwam/posttrain` and
calls the official trainer. Gradient checkpointing is off by default. With checkpointing on all layers
(`use_gradient_checkpointing=true gradient_checkpointing_layers=null`) the loss becomes NaN from step 4. Start it with
torchrun:

```bash
PYTHONPATH=. sharpa_policy_zoo/touchwam/.venv/bin/python -m sharpa_policy_zoo.touchwam.prepare \
  --manifest <dataset directory>/manifest.json \
  --run_dir runs/touchwam_mobile_tactile --pretrained /path/to/TouchWAM-Pretrain
# 4 nodes × 8 GPUs, started once on every node; further arguments are Hydra overrides, for example training.max_steps=40 for a smoke run
PYTHONPATH=. sharpa_policy_zoo/touchwam/.venv/bin/torchrun --nnodes 4 --node_rank <rank> --nproc_per_node 8 \
  --master_addr <master> --master_port 29511 -m sharpa_policy_zoo.touchwam.train --track mobile_tactile \
  --run_dir runs/touchwam_mobile_tactile --out runs/touchwam_mobile_tactile/train --pretrained /path/to/TouchWAM-Pretrain
# Continue from the latest full state after an interruption: add training.resume_ckpt_path=runs/touchwam_mobile_tactile/train/<timestamp> to the same command
```

TouchWAM's settings follow the benchmark's conventions. These are the settings, with the differences from the official
single-task recipe:

- Actions: 69-D (`mobile`). Arms and hands are relative to the current measured state (a − s<sub>t</sub>); torso and
  base are absolute. They go into TouchWAM's unified 80-D slots: left arm 0–6, left hand 10–31, right arm 34–40, right
  hand 44–65, and torso and base in the padding slots 68–78 of the pretraining. The other slots are masked. The official
  recipe uses end-effector poses for the arms and absolute joints for the hands, so the pretrained prior of the arms
  does not apply. A chunk has 32 steps, a[t+1 .. t+32]. Steps past `end_row` repeat the last row and are masked.
- Normalization: TouchWAM's quantile form. Relative values use a symmetric q99 per (step, dimension), clipped at 2.
  Absolute values and the proprioceptive state use q01/q99 per dimension, clipped at 3. The official default clips
  joints at 1, which would make the 2% of real torso and neck poses outside q01–q99 in the GrimoArena demonstrations
  unreachable. Clipping at 3 cuts no frame.
- Images: left eye of the head + left and right wrist on an L-shaped 384×320 canvas, 9 frames (one every 4 rows),
  without augmentation (the official recipe has none either).
- Touch: the grayscale depth images of Arena's TactileManager (60×60 per fingertip, `physics/tactile/image` in the
  recordings). Labels are resized by area to 32×32, and the encoder input is resized bilinearly to 224×224. The history
  is t−3 .. t and the future 8 frames, at 30 Hz (the native rate of the pretraining, so no transfer is needed). The
  encoder is the frozen SharpaWave. Force is not used.
- Training: full fine-tuning of TouchWAM-Pretrain, bf16; lr 5e-5, tactile lr 1e-5, tactile gradient clipping 0.3, global
  clipping 1.0, AdamW (0.9, 0.95), weight decay 0.01, cosine with 5% warmup and a minimum of 1%, all as in the official
  recipe. One model for 24 tasks, global batch 384 (official 8 × 48; here 32 GPUs × 12), about 5 epochs, weights saved
  every 5k steps. Gradient checkpointing is off (peak 48 GB per A800, about 22% faster per step). It takes about 18
  hours on 4 × 8 A800.

Outputs:

- ACT: `runs/act_*/{config.json,stats.json,policy_last.pt,checkpoints/epoch_N.pt}`
- Diffusion Policy: `runs/dp_*/{config.json,stats.json,policy_last.pt,checkpoints/step_N.pt}`, all EMA weights, about
  660 MB
- DM0.5: `runs/dm05_*/{dm05_run.json,manifest.json,pretrained.txt,assets/norm_stats.json,checkpoint-<step>/}`. Each
  checkpoint is a complete Hugging Face directory (`model.safetensors` with about 23 GB of float32 weights, the
  processor and `norm_stats.json`) plus accelerate's FSDP state (`optimizer.bin` about 41 GB, `pytorch_model_fsdp.bin`
  about 23 GB). `save_total_limit` keeps only the latest 3 by default.
  `sharpa_policy_zoo.dm05.export_checkpoint --run_dir runs/dm05_core --step 20000 --out exports/dm05_core_20000` exports
  only the files that inference needs.
- π0: `runs/pi0_*/{pi0_run.json,manifest.json,assets/,checkpoints/<step>/}`. Each checkpoint has `model.safetensors`
  (EMA weights for inference, about 14 GB), `model_raw.safetensors` (the weights being optimized) and the normalization
  statistics. Only the latest checkpoint keeps `train_state.pt` (optimizer state, about 24 GB).
- LingBot-VLA:
  `runs/lingbot_vla_*/{lingbot_run.json,paths.json,manifest.json,lingbot_train.yaml,robot_configs/d01.yaml,assets/norm_stats.json,checkpoints/global_step_<step>/}`.
  Checkpoints have the official format: a distributed checkpoint with the optimizer state, plus `hf_ckpt/` for inference
  (float32 weights and `lingbotvla_cli.yaml`). The official code does not delete old checkpoints; one is saved every 10k
  steps.
  `sharpa_policy_zoo.lingbot_vla.export_checkpoint --run_dir runs/lingbot_vla_core --step 40000 --out exports/lingbot_vla_core_40000`
  exports only the files that inference needs.
- MolmoAct2:
  `runs/molmoact2_*/{molmoact2_run.json,paths.json,manifest.json,assets/h5_source.json,checkpoints/step<N>/}`.
  Checkpoints have the official sharded format (model, optimizer and trainer state). One is saved every 10k steps, and
  the latest 20 are kept. Before inference, convert to the Hugging Face format with the official conversion script:
  `sharpa_policy_zoo.molmoact2.export_checkpoint --run_dir runs/molmoact2_core --step 50000 --out exports/molmoact2_core_50000`
  writes `hf_model/` (float32 weights, remote code, processor, and `norm_stats.json` with the statistics of the D01
  tag). The conversion reads the sharded checkpoint on the CPU, needs about 2 × 22 GB of memory and also needs the
  cached `Qwen/Qwen3-4B` tokenizer.
- TouchWAM: `runs/touchwam_*/{manifest.json,prepared/,text_cache/,train/<timestamp>/}`. The trainer writes one
  `checkpoint_step_<N>.safetensors` (about 25 GB) every 5k steps, plus `config.yaml`, `normalization_stats.json` and
  `training_data_contract.json`. It keeps only the latest full state for resuming (`accel_state_step_<N>/`).
  `sharpa_policy_zoo.touchwam.export_checkpoint --run_dir runs/touchwam_mobile_tactile/train --step <N>` writes
  `train/checkpoints/<N>/` for inference: links to the files above and to TouchWAM-Pretrain's tactile encoder, and the
  cache of encoded instructions `prompt_embeds.safetensors`. The cache is made on one GPU and checked to be
  bit-identical to online encoding.

Measured cost of π0 (8 × A800 80 GB, global batch 32, gradient checkpointing,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`): about 64 GB per GPU, and about 77 GB on rank 0, which also holds
the EMA weights; about 1.07 seconds per step, about 22 hours for 75k steps.

GR00T N1.7 (8 × A800 80 GB, global batch 256): about 19 GB per GPU, about 0.75 seconds per step, about 2 hours for 10k
steps. `runs/gr00t_*/checkpoint-N/` is about 34 GB, with the DeepSpeed optimizer state in `global_stepN/`. Inference
needs only `config.json`, `embodiment_id.json`, `model-*.safetensors`, `model.safetensors.index.json`,
`processor_config.json`, `statistics.json` and `experiment_cfg/`, about 7 GB.

To export only the files that π0 inference needs, use the command below. The EMA weights are stored in their inference
dtype: bfloat16 except for the norms, image embeddings and projections, about 6.6 GB. The export directory works
directly with `policy_model`:

```bash
PYTHONPATH=. sharpa_policy_zoo/pi0/.venv/bin/python -m sharpa_policy_zoo.pi0.export_checkpoint \
  --run_dir runs/pi0_core --step 20000 --out exports/pi0_core_step20000
```

Results of smoke runs (4 training sessions and 1 validation session unless stated):

| Check | Result |
| --- | --- |
| Replay policy in closed loop, from the start pose | Joint tracking error mostly below 0.05 rad, at most about 0.12 rad during contact |
| ACT: 400 training steps → offline evaluation → 300 steps in closed loop | All steps ran; val MAE 0.119 rad |
| π0: 40 training steps (random initialization) → offline evaluation → 200 steps in closed loop | All steps ran; the loss fell from 3.23 to 1.79 |
| DM0.5 on one GPU (4090 48 GB, `bf16_mixed` + `adamw_8bit`, batch 1): 3 training steps → export → offline evaluation | All steps ran; inference about 0.25 s per chunk, 32 GB of GPU memory |
| LingBot-VLA on 8 GPUs (A800 80GB, 10 training and 2 validation sessions): 100 training steps (interrupted at step 50, then `--resume`) → export → offline evaluation | All steps ran. Training samples and statistics are bit-identical to the official `VLADataset`/`compute_norm.py`, and inference is bit-identical to the official `deploy` (with images already resized to 224). Micro batch 16 per GPU peaks at 53 GB, about 2.3 s per step. Inference 0.63 s per chunk (0.18 s with `--compile`), about 9 GB of GPU memory |
| MolmoAct2 on 8 GPUs (same sessions): 100 training steps (interrupted at step 50, then `--resume`) → conversion to HF → offline evaluation | All steps ran. Training samples are bit-identical to the official LeRobot reader, the exported `norm_stats.json` equals the training statistics, and inference is bit-identical to `predict_action` of the model card. Batch 8 per GPU peaks at 19 GB, about 2.9 s per step. Inference 0.86 s per chunk in float32 (23 GB) and 0.51 s in bf16 (12 GB) |
| TouchWAM model trained on 4 × 8 A800, with the environment and code of this directory | The environment has the same versions of all 113 packages as the training environment. `prepare` on 2400 sessions gives the same hashes of `states.npy`/`actions.npy` and the same statistics. The composed configuration equals the `config.yaml` saved by the training, and the training samples are bit-identical. The instruction cache of `export_checkpoint` equals the evaluated one tensor by tensor, and the server returns bit-identical action chunks for the same recording. The server uses about 14 GB of GPU memory on a 4090 with one environment. The training itself was not repeated |

These runs only check that every step works. The error values say nothing about policy performance.

### The 24 Grimo tasks: LingBot-VLA, MolmoAct2, DP, ACT

All four policies are trained on the `mobile` track (66-D joints plus 3-D base velocity). As for the other policies, all
2400 sessions (100 per task) are used for training, without validation sessions. The number of rows kept per session and
the instructions come from the `manifest.json` of the dataset. `grimo24_kd20_20261207` is the name of the public dataset
in the scripts and configurations; `kd20` stands for the damping gain of 20 of the simulated neck joints (`kd` in
`sharpa_d01/robot/robot_config.json`).

```bash
# Writes joint.json (24 tasks) and T01.json … T24.json
.venv/bin/python -m sharpa_bench.grimo24_kd20_manifests \
  --data_root <dataset directory> --out /path/to/manifests
export MANIFESTS=/path/to/manifests
bash sharpa_bench/train_grimo24_kd20.sh lingbot_vla                        # 8 GPUs, one model for 24 tasks
bash sharpa_bench/train_grimo24_kd20.sh molmoact2                          # 8 GPUs, one model for 24 tasks
CUDA_VISIBLE_DEVICES=0,1 bash sharpa_bench/train_grimo24_kd20.sh dp        # 2 GPUs, trains 24 single-task models one after another
CUDA_VISIBLE_DEVICES=0 bash sharpa_bench/train_grimo24_kd20.sh act T01 T02 # 1 GPU, trains only the listed tasks
```

| Policy | Length | Settings that differ from the defaults or `configs/mobile.json` |
| --- | --- | --- |
| LingBot-VLA | 5 epochs | `--max_steps`, value in the script |
| MolmoAct2 | 5 epochs (global batch 64), cosine decay of the learning rate to the last step | `--max_duration`, value in the script; `--num_flow_timesteps 8` |
| DP | Default length, cosine decay of the learning rate to the last step | None |
| ACT | 6,000 epochs per task | None |

If the training of one task fails, the script stops. Pass the remaining task IDs as arguments to continue. Each
dataloader worker of LingBot-VLA keeps one H5 handle open per session, so the script raises `ulimit -n`. MolmoAct2 takes
8 flow time steps per sample. On 8 × A800 this is about 3.45 seconds per step with a peak of about 43 GB per GPU, about
7.3 days in total. Each dataloader worker opens at most 64 sessions at a time (`data.MAX_OPEN_READERS`), so memory does
not keep growing during a long training.

### FTP-1 (`mobile_tactile`)

First convert the sessions of the manifest to FTP-1's zarr. Then compute the normalization statistics and train with
FTP-1's own scripts. The default parameters are those of the benchmark's model (5 nodes × 8 A800 GPUs, global batch 320,
5 epochs). For the full description, see [ftp1/README.md](ftp1/README.md).

```bash
PYTHONPATH=. sharpa_policy_zoo/ftp1/.venv/bin/python -m sharpa_policy_zoo.ftp1.convert_dataset \
  --manifest /path/to/grimo24_kd20_20261207/manifest.json --out /path/to/run/zarr
export WORK_DIR=/path/to/run DATASET=/path/to/run/zarr WEIGHT=/path/to/ftp1_v0426_50kstep
bash sharpa_policy_zoo/ftp1/train.sh norm     # run only once
bash sharpa_policy_zoo/ftp1/train.sh train    # run once on every node; WORLD_SIZE/RANK/MASTER_* of a multi-node cluster job are read automatically
```

## 4. Policy server and evaluation

Start the server first; the client waits while the model loads. A server works for one client at a time, and a second
client resets it. By default the server listens only on the local machine
(127.0.0.1), because the protocol has no authentication or encryption. When the policy server and Arena are on different
machines, forward the port with SSH on the Arena machine (`ssh -N -L 8000:127.0.0.1:8000 <server machine>`). Only in a
trusted internal network, start the server with `--host 0.0.0.0` instead. The π0 server runs one inference before it
starts to listen. It uses eager execution by default. `--compile_mode max-autotune` makes inference faster, but the
first compilation takes several minutes, so it is done before the server listens.

These commands serve the models trained in section 3. FastWAM, Phoenix-MWA, OpenWAM and InternW0-Δ serve an export; see
[fastwam](fastwam/README.md), [phoenix_d01](phoenix_d01/README.md), [openwam](openwam/README.md) and
[internw0_delta](internw0_delta/README.md):

```bash
PYTHONPATH=. sharpa_policy_zoo/act/.venv/bin/python -m sharpa_policy_zoo.act.policy_model --run_dir runs/act_T01 --port 8000
PYTHONPATH=. sharpa_policy_zoo/dp/.venv/bin/python -m sharpa_policy_zoo.dp.policy_model --run_dir runs/dp_core --port 8000
PYTHONPATH=. sharpa_policy_zoo/pi0/.venv/bin/python -m sharpa_policy_zoo.pi0.policy_model --run_dir runs/pi0_core --port 8000
PYTHONPATH=. sharpa_policy_zoo/pi0/.venv/bin/python -m sharpa_policy_zoo.pi05.policy_model --run_dir runs/pi05_core --port 8000
PYTHONPATH=. HF_HUB_OFFLINE=1 sharpa_policy_zoo/gr00t_n17/.venv/bin/python -m sharpa_policy_zoo.gr00t_n17.policy_model \
  --checkpoint_dir runs/gr00t_core/checkpoint-10000 --track core --port 8000
PYTHONPATH=. sharpa_policy_zoo/dm05/.venv/bin/python -m sharpa_policy_zoo.dm05.policy_model --run_dir runs/dm05_core --port 8000
PYTHONPATH=. sharpa_policy_zoo/lingbot_vla/.venv/bin/python -m sharpa_policy_zoo.lingbot_vla.policy_model --run_dir runs/lingbot_vla_core --port 8000
PYTHONPATH=. sharpa_policy_zoo/molmoact2/.venv/bin/python -m sharpa_policy_zoo.molmoact2.policy_model --run_dir exports/molmoact2_core_50000 --port 8000
PYTHONPATH=. sharpa_policy_zoo/touchwam/.venv/bin/python -m sharpa_policy_zoo.touchwam.policy_model \
  --run_dir runs/touchwam_mobile_tactile/train --step <N> --exec_horizon 16 --port 8000
PYTHONPATH=. sharpa_policy_zoo/ftp1/.venv/bin/python -m sharpa_policy_zoo.ftp1.policy_model \
  --run_dir /path/to/run/checkpoints/ftp1/<exp> --step <N> --port 8000
```

### Serve the released checkpoints

The released checkpoints are on [Hugging Face](https://huggingface.co/Sharpa-Robotics/GrimoArena-checkpoints), one
folder per policy. ACT and DP have one model per task, in `act/T01` … `act/T24` and `dp/T01` … `dp/T24`. Download the
folder of one policy, for example π0:

```bash
export CKPT=/path/to/GrimoArena-checkpoints
uvx hf download Sharpa-Robotics/GrimoArena-checkpoints --include "pi0/*" --local-dir "$CKPT"
```

Then start its server. TouchWAM and FTP-1 use the track `mobile_tactile`, all others `mobile`:

```bash
PYTHONPATH=. sharpa_policy_zoo/act/.venv/bin/python -m sharpa_policy_zoo.act.policy_model --run_dir "$CKPT/act/T01" --port 8000
PYTHONPATH=. sharpa_policy_zoo/dp/.venv/bin/python -m sharpa_policy_zoo.dp.policy_model --run_dir "$CKPT/dp/T01" --port 8000
PYTHONPATH=. sharpa_policy_zoo/pi0/.venv/bin/python -m sharpa_policy_zoo.pi0.policy_model --run_dir "$CKPT/pi0" --port 8000
PYTHONPATH=. sharpa_policy_zoo/pi0/.venv/bin/python -m sharpa_policy_zoo.pi05.policy_model --run_dir "$CKPT/pi05" --port 8000
PYTHONPATH=. sharpa_policy_zoo/gr00t_n17/.venv/bin/python -m sharpa_policy_zoo.gr00t_n17.policy_model \
  --checkpoint_dir "$CKPT/gr00t_n1_7/checkpoint" --track mobile --port 8000
PYTHONPATH=. sharpa_policy_zoo/dm05/.venv/bin/python -m sharpa_policy_zoo.dm05.policy_model --run_dir "$CKPT/dm05" --port 8000
PYTHONPATH=. sharpa_policy_zoo/lingbot_vla/.venv/bin/python -m sharpa_policy_zoo.lingbot_vla.policy_model \
  --run_dir "$CKPT/lingbot_vla" --tokenizer /path/to/Qwen2.5-VL-3B-Instruct --port 8000
PYTHONPATH=. sharpa_policy_zoo/molmoact2/.venv/bin/python -m sharpa_policy_zoo.molmoact2.policy_model --run_dir "$CKPT/molmoact2" --port 8000
PYTHONPATH=. sharpa_policy_zoo/fastwam/.venv/bin/python -m sharpa_policy_zoo.fastwam.policy_model \
  --run_dir "$CKPT/fastwam" --weights-root /path/to/fastwam-weights --execute-steps 24 --port 8000
PYTHONPATH=. sharpa_policy_zoo/openwam/.venv/bin/python -m sharpa_policy_zoo.openwam.policy_model --run_dir "$CKPT/openwam" --port 8000
PYTHONPATH=. sharpa_policy_zoo/internw0_delta/.venv/bin/python -m sharpa_policy_zoo.internw0_delta.policy_model \
  --run_dir "$CKPT/internw0_delta" --weights-root /path/to/internw0-weights --port 8000
PYTHONPATH=. sharpa_policy_zoo/touchwam/.venv/bin/python -m sharpa_policy_zoo.touchwam.policy_model --run_dir "$CKPT/touchwam" --port 8000
PYTHONPATH=. sharpa_policy_zoo/ftp1/.venv/bin/python -m sharpa_policy_zoo.ftp1.policy_model --run_dir "$CKPT/ftp1" --port 8000
# Phoenix-MWA: with the Python environment of phoenix_d01/README.md and from that folder, because it has its own protocol package
cd sharpa_policy_zoo/phoenix_d01 && PHOENIX_ALLOW_GPU=1 <phoenix-python> -m phoenix_d01.server --export "$CKPT/phoenix" \
  --upstream-root vendor/Phoenix-MWA --port 8000
```

- The commands use the environments of section 2. An environment built by `launch env <policy>` has its Python at
  `<work directory>/envs/<directory>/<hash>/project/.venv/bin/python`, with the directory of the table (`pi0` for π0.5).
- The released checkpoints carry no training step, so `--step` is not needed.
- LingBot-VLA, FastWAM, InternW0-Δ and Phoenix-MWA also need pretrained weights that the release does not include:
  Qwen2.5-VL-3B-Instruct, the `--weights-root` directories described in the READMEs of FastWAM and InternW0-Δ, and the
  files in the Phoenix-MWA checkout. GR00T N1.7 also needs `nvidia/Cosmos-Reason2-2B` in the Hugging Face cache.
- The default arguments of the servers are those of the leaderboard results. Only FastWAM needs `--execute-steps 24`.
- To evaluate a released checkpoint in simulation, follow "Released checkpoints" in
  [evaluate-d01-policy](../skills/user/evaluate-d01-policy/SKILL.md#released-checkpoints).
- π0 and π0.5 download the PaliGemma tokenizer from GCS on the first run. On an offline machine, first put it at
  `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`. FTP-1 needs the same file; see its README.
- The released TouchWAM checkpoint includes TouchWAM-Pretrain's tactile encoder (`tactile_encoder/`).

The TouchWAM server reads the `checkpoints/<step>/` written by `export_checkpoint`. It reads the encoded instructions
from `prompt_embeds.safetensors`, so UMT5 (10.6 GiB) does not go to the GPU. The server needs about 15.6 GB of GPU
memory and fits on one 48 GB 4090 together with the Arena simulation. Environments that request actions share one
denoising loop (`--max_batch`, default 10). It uses 10 denoising steps and executes the first 16 of the 32 steps in a
chunk (`--exec_horizon 16`, the setting of the benchmark evaluation).

The MolmoAct2 server reads the output directory of `export_checkpoint` and calls `predict_action` as in the official
model card (D01 tag, continuous actions, 10 steps, `normalize_language=True`). The default is float32, as in the
official reported experiments (about 24–26 GB of GPU memory). `--bf16` uses bfloat16 weights with autocast (within 16
GB), and `--cuda_graph` turns on the CUDA graph of the action expert.

The LingBot-VLA server uses bfloat16 weights by default (`--fp32` for float32). `--compile` is the official
`--use_compile`. The Qwen directory defaults to the path used in training. On another machine or with the released
checkpoint, set it with `--tokenizer`.

The GR00T server runs all environments that request actions in one batch (about 0.2 seconds for 2 environments on an
A800). On the `mobile_tactile` track it reads `tactile_norm.json` from the parent directory of the checkpoint.

DM0.5 runs one inference before it serves. Its float32 weights take about 23 GB and inference peaks at about 32 GB of
GPU memory, so one 48 GB 4090 can serve it.

Offline evaluation sends the recorded frames of the validation sessions to the policy step by step and compares the
executed joint targets with the recorded ones (rad). `--track` is the same as in training. The manifest of the public
dataset has no validation sessions, so use `--split train`:

```bash
.venv/bin/python -m sharpa_bench.offline_eval --embodiment sharpa_d01 --manifest <manifest.json> --track mobile --port 8000 --out offline_eval.json
```

Closed loop in simulation: the scene JSON of a Grimo task includes its success conditions. An episode succeeds when the
conditions hold for the hold time, and times out at the task's time limit. Both end the episode. For the complete
evaluation under the public setting (`grimo_eval` → `experiment_runner` → `grimo_report`), see
[evaluate-d01-policy](../skills/user/evaluate-d01-policy/SKILL.md). To write an experiment configuration yourself, set
the scene (`scene_config`), the start pose (`robot_config`) and touch (`enable_tactile`) under `environment`. Under
`policy`, use `sharpa_bench.bench_remote_policy.BenchRemotePolicy` with a `track` and an instruction. `<run>` is the run
name in the experiment configuration:

```bash
.venv/bin/python -m sharpa_d01.experiment_runner \
  --experiment_config <experiment_config>.yaml --output_dir outputs/bench_act \
  runs.<run>.policy.port=8000 \
  runs.<run>.policy.output_dir=outputs/bench_act/rollouts "runs.<run>.policy.tracked_objects=[<object>,...]"
```

With `output_dir` set, every episode of every environment writes an mp4 of the head camera (`video_cameras` puts several
cameras side by side) and the position of each object in `tracked_objects` relative to the environment origin at every
step (JSON). A policy with touch needs an experiment configuration with `track: mobile_tactile` (or
`mobile_stereo_tactile`) and `enable_tactile: true`. On the tactile tracks each policy declares in the handshake which
fingertip inputs it reads (`tactile_inputs`: `force` for the 6-D force and torque, `deform3` for the three-channel
deformation map, `gray` for the grayscale depth image), and the client sends only those. The last two need fingertip
deformation enabled in the simulation, which is the default.

The closed loop should start from the common start pose of the recorded data. Create the robot configuration from the
data with `.venv/bin/python -m sharpa_d01.evaluation.ready_pose --episodes <session>/recording.hdf5 --out ...` and use it
as the `robot_config` of the experiment configuration. One session is enough, because all start from the same pose.

Check the connection with the replay policy first. The replay server compares the joint state observed at every step
with the recorded state and prints the error to its log. On the tactile tracks it also compares live touch with recorded
touch.

```bash
.venv/bin/python -m sharpa_policy_zoo.replay.model --episode <session>/recording.hdf5 --port 8000
```
