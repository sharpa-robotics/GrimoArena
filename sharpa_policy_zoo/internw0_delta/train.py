# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Post-train InternW0-delta on D01 with upstream scripts/train.py and the prepared Hydra configs.

Run under torchrun. DeepSpeed ZeRO-1 is configured through the same environment variables that ``accelerate launch``
would set. The VAE and the VLM encode every sample online, as in the upstream RoboDojo recipe. A restarted run
resumes the full state saved in ``--out``; a fresh one loads InternW0-Delta-Base weights only.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
from pathlib import Path


def training_state_exists(out: Path) -> bool:
    state = Path(out) / "checkpoints" / "state"
    return state.is_dir() and any((path / "trainer_state.json").is_file() for path in state.iterdir() if path.is_dir())


def accelerate_environment(upstream: Path, zero_stage: int = 1) -> dict[str, str]:
    """Environment equivalent to upstream scripts/accelerate_configs/accelerate_zero<stage>_ds.yaml."""
    return {
        "ACCELERATE_USE_DEEPSPEED": "true",
        "ACCELERATE_DEEPSPEED_CONFIG_FILE": str(
            upstream / "scripts" / "ds_configs" / f"ds_zero{zero_stage}_config.json"
        ),
        "ACCELERATE_DEEPSPEED_ZERO3_INIT": "false",
        "PYTHONUNBUFFERED": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": os.environ.get("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1"),
        "WANDB_MODE": os.environ.get("WANDB_MODE", "offline"),
    }


def build_invocation(args) -> tuple[list[str], dict[str, str]]:
    """Return upstream overrides and environment for the training run without importing torch."""
    from sharpa_policy_zoo.internw0_delta.prepare import prepared_paths
    from sharpa_policy_zoo.internw0_delta.recipe import upstream_overrides, weight_environment

    paths = prepared_paths(args.prepared)
    assert (paths["hydra"] / "task" / "d01.yaml").is_file(), f"Run prepare first: {args.prepared}"
    world_size = int(os.environ.get("WORLD_SIZE", args.world_size))
    resume = "auto" if training_state_exists(args.out) else str(Path(args.weights_root).resolve() / "pretrain.pt")
    overrides = upstream_overrides(
        hydra_dir=paths["hydra"],
        out=Path(args.out).resolve(),
        world_size=world_size,
        resume=resume,
        global_batch=args.global_batch,
        max_steps=args.max_steps,
        extra=list(args.override),
    )
    environment = {**weight_environment(args.weights_root), **accelerate_environment(Path(args.upstream or "."))}
    return overrides, environment


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_zoo.internw0_delta.recipe import GLOBAL_BATCH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True, help="Output directory of prepare")
    parser.add_argument("--weights-root", type=Path, required=True, help="Backbones and pretrain.pt (Delta Base)")
    parser.add_argument("--out", type=Path, required=True, help="Training output directory")
    parser.add_argument("--upstream", type=Path, default=None)
    parser.add_argument("--global-batch", type=int, default=GLOBAL_BATCH)
    parser.add_argument("--max-steps", type=int, default=None, help="Shorten the schedule, e.g. for acceptance runs")
    parser.add_argument("--world-size", type=int, default=1, help="Used only when WORLD_SIZE is unset")
    parser.add_argument("--override", action="append", default=[], help="Extra Hydra override; repeatable")
    parser.add_argument("--dry-run", action="store_true", help="Print the upstream invocation and exit")
    args = parser.parse_args(argv)

    from sharpa_policy_zoo.internw0_delta.prepare import run_upstream_script, upstream_root

    args.upstream = upstream_root(args.upstream) if not args.dry_run or args.upstream else args.upstream
    overrides, environment = build_invocation(args)
    if args.dry_run:
        print(json.dumps({"overrides": overrides, "environment": environment}, indent=1))
        print("scripts/train.py " + shlex.join(overrides))
        return 0
    run_upstream_script(args.upstream, "scripts/train.py", overrides, environment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
