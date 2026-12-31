# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Post-train LingBot-VLA on a dataset manifest with LingBot-VLA's own training script; always run under torchrun.

Example (one node, 8 GPUs)::

    torchrun --standalone --nproc_per_node 8 -m sharpa_policy_zoo.lingbot_vla.train \
        --run_config sharpa_policy_zoo/lingbot_vla/configs/core.json --manifest manifest.json \
        --run_dir runs/lingbot_vla_core --pretrained /path/to/lingbot-vla-4b --tokenizer /path/to/Qwen2.5-VL-3B-Instruct

Rank 0 writes the run settings, the manifest, the D01 robot config and the normalization statistics into the run
directory, then every rank runs ``tasks/vla/train_lingbotvla.py`` from the pinned LingBot-VLA checkout with the
real-robot recipe, the D01 settings and ``D01VLADataset`` in place of its LeRobot dataset. The script's own
FSDP2 training, schedule and checkpoints are unchanged: ``<run_dir>/checkpoints/global_step_<step>/`` holds the
distributed checkpoint with the optimizer state and ``hf_ckpt/``, the weights served for inference. ``--resume``
continues from the latest checkpoint, as the recipe's ``enable_resume`` does.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib.util
import json
import logging
import os
import sys
import time
import types
from pathlib import Path

import lingbotvla.utils.normalize as _normalize

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_zoo.lingbot_vla.d01_policy import (
    CAMERAS,
    DATA_NAME,
    UPSTREAM_DIR,
    LingbotRunConfig,
    RunPaths,
    joint_groups,
    write_robot_config,
    write_train_config,
)
from sharpa_policy_zoo.lingbot_vla.data import DATA_ROOT_ENV, D01VLADataset, compute_norm_stats

logger = logging.getLogger(__name__)

TRAIN_SCRIPT = "tasks/vla/train_lingbotvla.py"
"""LingBot-VLA's training script, relative to ``UPSTREAM_DIR``."""

# Command-line overrides of LingbotRunConfig fields, applied on top of --run_config.
_RUN_OVERRIDES = ("max_steps", "global_batch_size", "micro_batch_size", "lr", "save_steps", "num_workers")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_config", type=Path, default=None, help="LingbotRunConfig JSON; defaults if unset")
    parser.add_argument("--manifest", type=Path, default=None, help="Dataset manifest; required unless resuming")
    parser.add_argument("--data_root", type=Path, default=None, help="Relocate the manifest's session root")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, default=None, help="LingBot-VLA checkpoint (lingbot-vla-4b)")
    parser.add_argument("--tokenizer", type=Path, default=None, help="Qwen2.5-VL-3B-Instruct directory")
    parser.add_argument("--resume", action="store_true", help="Continue from the latest checkpoint of run_dir")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--global_batch_size", type=int, default=None)
    parser.add_argument("--micro_batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    return parser.parse_args(argv)


def run_config_from_args(args) -> LingbotRunConfig:
    """Return the run settings: the saved ones when resuming, otherwise ``--run_config``; overrides apply to both."""
    if args.resume:
        run = LingbotRunConfig.load(args.run_dir.resolve())
    elif args.run_config is not None:
        run = LingbotRunConfig.from_json(args.run_config)
    else:
        run = LingbotRunConfig()
    overrides = {name: getattr(args, name) for name in _RUN_OVERRIDES if getattr(args, name) is not None}
    return dataclasses.replace(run, **overrides)


def has_checkpoints(run_dir: Path) -> bool:
    checkpoints = run_dir / "checkpoints"
    return checkpoints.is_dir() and any(path.name.startswith("global_step_") for path in checkpoints.iterdir())


def norm_stats_data_config(run: LingbotRunConfig) -> types.SimpleNamespace:
    """Return the data settings that ``FeatureTransform`` reads when computing statistics."""
    return types.SimpleNamespace(
        joints=[str({group.name: group.width}) for group in joint_groups(run.track)],
        cameras=list(CAMERAS.values()),
        chunk_size=run.chunk_size,
        norm_type=run.norm_type,
        norm_stats_file=None,
    )


def prepare_run_dir(args, run: LingbotRunConfig, paths: RunPaths, world_size: int) -> None:
    """Write the run's settings, manifest, robot config, statistics and training config into the run directory."""
    if not args.resume:
        assert args.manifest is not None, "--manifest is required unless resuming"
        assert not has_checkpoints(paths.run_dir), f"{paths.run_dir} already has checkpoints; use --resume"
        paths.run_dir.mkdir(parents=True, exist_ok=True)
        run.save(paths.run_dir)
        paths.save()
        DatasetManifest.load(args.manifest, root=args.data_root).save(paths.manifest)
        write_robot_config(paths.robot_config_root, run.track)
        dataset = D01VLADataset(
            str(paths.manifest),
            DATA_NAME,
            norm_stats_data_config(run),
            str(paths.robot_config_root),
            do_nomalize=False,
            track=run.track,
        )
        logger.info("Computing normalization statistics over %d samples", len(dataset))
        norm_stats, count = compute_norm_stats(dataset, run.micro_batch_size, processes=min(64, os.cpu_count() or 1))
        _normalize.save(paths.norm_stats, norm_stats, count)
    else:
        assert has_checkpoints(paths.run_dir), f"No checkpoint to resume in {paths.run_dir}"
    write_train_config(run, paths, world_size)


def wait_for_rank_zero(marker: Path, launch_id: str, timeout_s: float = 3600.0) -> None:
    """Wait until rank 0 has written ``launch_id`` to ``marker``; the training script sets up NCCL only later."""
    deadline = time.monotonic() + timeout_s
    while not (marker.is_file() and marker.read_text().strip() == launch_id):
        assert time.monotonic() < deadline, f"Rank 0 did not prepare the run directory within {timeout_s} s"
        time.sleep(5.0)


def load_train_script() -> types.ModuleType:
    """Import LingBot-VLA's training script from the pinned checkout."""
    path = UPSTREAM_DIR / TRAIN_SCRIPT
    assert path.is_file(), f"{path} is missing; run sharpa_policy_zoo/lingbot_vla/setup_env.sh"
    spec = importlib.util.spec_from_file_location("lingbot_vla_upstream_train", path)
    module = importlib.util.module_from_spec(spec)
    # The script's dataclasses resolve their annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    args = parse_args(argv)
    assert "LOCAL_RANK" in os.environ, "Run under torchrun, as LingBot-VLA's training script requires"
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    run_dir = args.run_dir.resolve()
    run = run_config_from_args(args)
    if args.resume:
        paths = RunPaths.load(run_dir)
    else:
        assert args.pretrained is not None and args.tokenizer is not None, "--pretrained and --tokenizer are required"
        paths = RunPaths(run_dir, args.pretrained.resolve(), args.tokenizer.resolve())
    launch_id = json.dumps([os.environ.get("TORCHELASTIC_RUN_ID", ""), os.environ.get("MASTER_PORT", "")])
    marker = run_dir / "prepared"
    if rank == 0:
        prepare_run_dir(args, run, paths, world_size)
        if args.resume:
            # Record the overrides the resumed run trains with.
            run.save(run_dir)
        marker.write_text(launch_id + "\n")
    else:
        wait_for_rank_zero(marker, launch_id)
    if args.data_root is not None:
        os.environ[DATA_ROOT_ENV] = str(args.data_root.resolve())
    module = load_train_script()
    module.VLADataset = functools.partial(D01VLADataset, track=run.track)
    sys.argv = [str(UPSTREAM_DIR / TRAIN_SCRIPT), str(paths.train_config)]
    module.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
