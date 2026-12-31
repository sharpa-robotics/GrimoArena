# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Export one checkpoint of a DM0.5 run as a minimal run directory that ``policy_model`` can serve.

The export holds ``dm05_run.json``, ``manifest.json`` and ``checkpoint-<step>/`` with the model, the processor and
the norm stats, but no optimizer, scheduler or trainer state. ``EXPORT_COMPLETE`` is written last.

Example::

    python -m sharpa_policy_zoo.dm05.export_checkpoint --run_dir runs/dm05_core --step 20000 --out exports/dm05_core_20000
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

# Trainer state that serving does not need; accelerate FSDP saves the optimizer and sharded model as .bin files.
_TRAINING_STATE = (
    "optimizer.pt",
    "optimizer.bin",
    "pytorch_model_fsdp.bin",
    "scheduler.pt",
    "trainer_state.json",
    "training_args.bin",
)


def export_checkpoint(run_dir: Path, step: int, out_dir: Path) -> Path:
    """Write the served files of ``run_dir``'s checkpoint ``step`` to ``out_dir`` and return the checkpoint dir."""
    source = run_dir / f"checkpoint-{step}"
    assert (source / "config.json").is_file(), f"{source} has no config.json"
    assert (source / "norm_stats.json").is_file(), f"{source} has no norm_stats.json"
    assert not (out_dir / "EXPORT_COMPLETE").exists(), f"{out_dir} is already exported"
    target = out_dir / source.name
    target.mkdir(parents=True, exist_ok=True)
    for name in ("dm05_run.json", "manifest.json"):
        shutil.copyfile(run_dir / name, out_dir / name)
    for path in source.iterdir():
        if path.name in _TRAINING_STATE or path.name.startswith("rng_state") or path.is_dir():
            continue
        shutil.copyfile(path, target / path.name)
    (out_dir / "EXPORT_COMPLETE").write_text(json.dumps({"run": run_dir.name, "step": step}) + "\n")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    target = export_checkpoint(args.run_dir.resolve(), args.step, args.out)
    print(f"Exported {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
