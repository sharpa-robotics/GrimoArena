# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Post-train TouchWAM on a prepared D01 run directory with TouchWAM's own trainer; always run under torchrun.

Example (one node, 8 GPUs; ``prepare`` has filled ``<run dir>``)::

    torchrun --standalone --nproc_per_node 8 -m sharpa_policy_zoo.touchwam.train --track mobile_tactile \
        --run_dir <run dir> --out <run dir>/train --pretrained /path/to/TouchWAM-Pretrain [hydra overrides]

Every rank runs ``scripts/train.py`` of the pinned TouchWAM checkout (DeepSpeed ZeRO-2 through Accelerate) with
``configs/<track>.yaml`` composed on top of TouchWAM's ``touchwam/posttrain`` recipe and the D01 dataset
registered. The trainer writes ``<out>/<timestamp>/``: ``checkpoint_step_<step>.safetensors`` every
``training.save_steps``, ``config.yaml``, ``normalization_stats.json`` and ``training_data_contract.json``;
``export_checkpoint`` turns one step into the served ``<out>/checkpoints/<step>/``. Extra arguments are Hydra
overrides, e.g. ``training.max_steps=40`` for a smoke run or ``training.resume_ckpt_path=<out>/<timestamp>`` to
continue from the latest full state.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from sharpa_policy_zoo.touchwam.upstream import CONFIGS, dataloader_overrides, load_script, run_paths, set_runtime_env


def parse_args(argv=None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--track", default="mobile_tactile", help="D01 config in sharpa_policy_zoo/touchwam/configs")
    parser.add_argument("--run_dir", type=Path, required=True, help="Run directory filled by prepare")
    parser.add_argument("--out", type=Path, required=True, help="Trainer output directory (training.output_path)")
    parser.add_argument("--pretrained", type=Path, required=True, help="TouchWAM-Pretrain directory")
    return parser.parse_known_args(argv)


def main(argv=None) -> int:
    args, overrides = parse_args(argv)
    assert "LOCAL_RANK" in os.environ, "Run under torchrun, as TouchWAM's trainer requires"
    assert (CONFIGS / f"{args.track}.yaml").is_file(), f"no TouchWAM config for track {args.track}"
    for name, path in run_paths(args.run_dir).items():
        assert path.exists(), f"{path} ({name}) is missing; run sharpa_policy_zoo.touchwam.prepare first"
    set_runtime_env(args.pretrained)
    import sharpa_policy_zoo.touchwam.data  # noqa: F401 - registers d01_grimo_touchwam with TouchWAM

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    trainer = load_script("scripts/train.py")
    sys.argv = [
        trainer.__file__,
        "--config-dir",
        str(CONFIGS),
        "--config-name",
        args.track,
        *dataloader_overrides(args.run_dir.resolve()),
        f"training.output_path={out}",
        # Hydra's own job files go next to the outputs, not into the source snapshot (the working directory).
        f"hydra.run.dir={out / 'hydra'}",
        *overrides,
    ]
    trainer.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
