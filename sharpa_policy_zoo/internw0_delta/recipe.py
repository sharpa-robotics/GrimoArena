# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 training recipe for InternW0-delta and the Hydra config files that upstream entry points read.

The recipe is upstream configs/task/robodojo.yaml (post-training from InternW0-Delta-Base) with the deviations in
``DEVIATIONS``. Upstream scripts/train.py and tools/text_cache.py run unchanged with ``task=d01`` and
``hydra.searchpath`` pointing at the directory written by ``write_hydra_configs``. As upstream, the VAE and the VLM
encode every training sample online (color jitter rules out frozen encoder caches); prompts come from the T5 cache.
"""

from __future__ import annotations

import json
import os
import yaml
from pathlib import Path

from sharpa_policy_zoo.internw0_delta.contract import GEOMETRY

GLOBAL_BATCH = 256
"""Global batch of the released checkpoint: 8 per GPU without accumulation on 32 GPUs (upstream RoboDojo: 1024)."""
MICRO_BATCH = 8
"""Per-GPU batch of upstream RoboDojo; the global batch is reached with gradient accumulation."""

TASK = {
    "batch_size": MICRO_BATCH,
    "num_workers": 8,
    "lr_scheduler_type": "cosine",
    "learning_rate": 5.0e-05,
    "num_epochs": 5,
    "max_steps": None,
    "log_every": 10,
    "save_every": 2020,
    "max_weight_checkpoints": 5,
    "eval_every": 500,
    "eval_max_videos": None,
    "weight_decay": 0.01,
    "mixed_precision": "bf16",
    "seed": 42,
    "save_training_state": True,
    "save_on_train_end": True,
    "pin_memory": True,
    "model": {
        "mot_checkpoint_mixed_attn": True,
        "mot_checkpoint_layer_stride": 2,
        "action_dit_pretrained_path": None,
        "skip_dit_load_from_pretrain": True,
        "understanding": {"enabled": True, "defer_image_transfer": True, "precompute_metadata": True},
        "future_delta": {"num_views": 1},
    },
}
"""Upstream robodojo task values with ``num_epochs`` 10 -> 5 and ``save_every`` 2500 -> 2020 (a fifth of a 10,100-step
epoch at global batch 256); the understanding infra keys only change speed."""

DEVIATIONS = (
    ("data", "D01 H5 sessions through the shared EpisodeReader and manifest instead of a LeRobot export"),
    ("action space", "mobile69 in 80 canonical slots: each hand's 22 joints fill ee+gripper+hand (9+1+12)"),
    ("actions", "arm/hand targets relative to the observation-row state; upstream RoboDojo is absolute"),
    ("statistics", "z-score fitted on the training split of the D01 manifest, over the encoded targets"),
    ("timing", "same step counts at 30 Hz instead of 25 Hz: 1.067 s chunk, 7.5 Hz video, 1.067 s memory look-back"),
    (
        "wrist views",
        "480x480 wrists resized to 480x640 before the shared 240x320 processor resize; the VLM sees them 4:3",
    ),
    ("schedule", "5 epochs instead of 10 (epochs are unified across the benchmark)"),
    ("batch", "global batch 256 (8 per GPU, no accumulation on 32 GPUs) instead of 1024; learning rate unchanged"),
)


def accumulation_steps(world_size: int, global_batch: int = GLOBAL_BATCH, micro_batch: int = MICRO_BATCH) -> int:
    """Gradient accumulation that reaches ``global_batch`` on ``world_size`` GPUs."""
    per_step = micro_batch * world_size
    assert world_size > 0 and global_batch % per_step == 0, f"{global_batch} is not a multiple of {per_step}"
    return global_batch // per_step


def write_hydra_configs(
    out_dir: Path,
    *,
    track: str,
    source_dir: Path,
    stats_path: Path,
    text_cache_dir: Path,
) -> Path:
    """Write ``data/d01.yaml`` and ``task/d01.yaml`` under ``out_dir``; returns ``out_dir``."""
    from sharpa_policy_zoo.internw0_delta.data import build_data_config

    out_dir = Path(out_dir)
    data = build_data_config(track, str(source_dir), str(stats_path), str(text_cache_dir))
    task = {
        "defaults": [{"override /data": "d01"}, {"override /model": "wam"}, "_self_"],
        **TASK,
        "video_latent_cache": "off",
        "d01": {"track": track, "geometry": GEOMETRY.__dict__, "deviations": dict(DEVIATIONS)},
    }
    for group, payload, header in (("data", data, ""), ("task", task, "# @package _global_\n")):
        path = out_dir / group / "d01.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(header + yaml.safe_dump(payload, sort_keys=False))
        os.replace(tmp, path)
    return out_dir


def weight_environment(weights_root: Path) -> dict[str, str]:
    """Environment that points upstream at the backbone layout of docs/models.md under ``weights_root``."""
    root = Path(weights_root).resolve()
    return {
        "WAM_CHECKPOINT_ROOT": str(root),
        "WAM_PRETRAIN_CHECKPOINT": str(root / "pretrain.pt"),
        "WAM_VLM_PATH": str(root / "RynnBrain1.1-2B"),
        "HF_HUB_OFFLINE": "1",
    }


def upstream_overrides(
    *,
    hydra_dir: Path,
    out: Path,
    world_size: int,
    resume: str,
    global_batch: int = GLOBAL_BATCH,
    max_steps: int | None = None,
    extra: list[str] = (),
) -> list[str]:
    """Hydra overrides for upstream scripts/train.py; encoders always run online."""
    overrides = [
        f"hydra.searchpath=[file://{Path(hydra_dir).resolve()}]",
        "task=d01",
        f"output_dir={out}",
        f"gradient_accumulation_steps={accumulation_steps(world_size, global_batch)}",
        f"resume={resume}",
        "video_latent_cache=off",
    ]
    if max_steps is not None:
        overrides.append(f"max_steps={int(max_steps)}")
    return overrides + list(extra)


def describe(world_size: int, samples: int, global_batch: int = GLOBAL_BATCH) -> dict:
    """Optimizer steps per epoch and in total for a training split of ``samples`` windows."""
    steps = -(-samples // global_batch)
    return dict(
        world_size=world_size,
        micro_batch=MICRO_BATCH,
        accumulation=accumulation_steps(world_size, global_batch),
        global_batch=global_batch,
        samples=samples,
        steps_per_epoch=steps,
        epochs=TASK["num_epochs"],
        total_steps=steps * TASK["num_epochs"],
    )


if __name__ == "__main__":
    print(json.dumps(describe(32, 2_585_500), indent=1))
