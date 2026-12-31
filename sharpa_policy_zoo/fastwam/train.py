# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Train FastWAM with the public launcher's torchrun process topology."""

import argparse
import os
from pathlib import Path

from omegaconf import OmegaConf

from .config import ROOT
from .workflow import configure

GLOBAL_BATCH = 1024
"""Official RoboTwin global batch: 16 per GPU on 64 GPUs."""


def gradient_accumulation(global_batch, batch_size, world_size):
    """Return the accumulation steps that make batch_size x steps x world_size equal global_batch."""
    assert (
        global_batch % (batch_size * world_size) == 0
    ), f"Global batch {global_batch} is not divisible by {batch_size} per GPU x {world_size} GPUs"
    return global_batch // (batch_size * world_size)


def build_config(args):
    """Resolve prepared data and model assets without constructing a model."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    grad_accum = args.grad_accum
    if grad_accum is None:
        grad_accum = gradient_accumulation(getattr(args, "global_batch", GLOBAL_BATCH), args.batch_size, world_size)
    config = configure(
        data_dir=args.prepared,
        derived=args.derived,
        weights_root=args.weights_root,
        output_dir=args.out,
        track=args.track,
        steps=args.steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=grad_accum,
        workers=args.workers,
        save_every=args.save_every,
        eval_every=args.eval_every,
        seed=args.seed,
        vae_cache=getattr(args, "vae_cache", None),
    )
    config.runtime = {"expected_world_size": world_size}
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--track", choices=("core", "mobile"), default="mobile")
    parser.add_argument("--vae-cache", type=Path, help="Completed training-window VAE cache")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int)
    duration.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8, help="Per-GPU micro-batch")
    accumulation = parser.add_mutually_exclusive_group()
    accumulation.add_argument(
        "--global-batch", type=int, default=GLOBAL_BATCH, help="Accumulation is derived from WORLD_SIZE"
    )
    accumulation.add_argument("--grad-accum", type=int, help="Explicit accumulation; overrides --global-batch")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    config = build_config(args)
    args.out.mkdir(parents=True, exist_ok=True)
    # All torchrun ranks compose the same immutable configuration. Serialize its publication.
    import fcntl

    with (args.out / ".config.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        path = args.out / "requested-config.yaml"
        temporary = args.out / "requested-config.yaml.pending"
        OmegaConf.save(config, temporary)
        temporary.replace(path)
    if args.plan_only:
        return 0
    os.environ.update(
        ACCELERATE_USE_DEEPSPEED="true",
        ACCELERATE_DEEPSPEED_CONFIG_FILE=str(ROOT / "configs/deepspeed_zero1.json"),
        ACCELERATE_MIXED_PRECISION=str(config.mixed_precision),
        DIFFSYNTH_MODEL_BASE_PATH=str(args.weights_root),
        DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    from .train_gpu import main as train

    command = ["--config", str(path)]
    if args.resume:
        command.extend(["--resume", str(args.resume)])
    return train(command)


if __name__ == "__main__":
    raise SystemExit(main())
