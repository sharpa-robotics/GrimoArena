# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Export one checkpoint of a LingBot-VLA run as a minimal run directory that ``policy_model`` can serve.

The export holds the run settings, the manifest, the robot config, the normalization statistics and
``checkpoints/global_step_<step>/hf_ckpt/``, but not the distributed checkpoint with the optimizer state.
``EXPORT_COMPLETE`` is written last.

Example::

    python -m sharpa_policy_zoo.lingbot_vla.export_checkpoint --run_dir runs/lingbot_vla_core --step 40000 \
        --out exports/lingbot_vla_core_40000
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

# Run-level files that serving reads, relative to the run directory.
_SERVED_FILES = ("lingbot_run.json", "paths.json", "manifest.json", "assets/norm_stats.json", "robot_configs/d01.yaml")


def export_checkpoint(run_dir: Path, step: int, out_dir: Path) -> Path:
    """Write the served files of ``run_dir``'s checkpoint ``step`` to ``out_dir`` and return the checkpoint dir."""
    source = run_dir / "checkpoints" / f"global_step_{step}" / "hf_ckpt"
    assert (source / "lingbotvla_cli.yaml").is_file(), f"{source} has no lingbotvla_cli.yaml"
    assert not (out_dir / "EXPORT_COMPLETE").exists(), f"{out_dir} is already exported"
    for name in _SERVED_FILES:
        target = out_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run_dir / name, target)
    target = out_dir / "checkpoints" / f"global_step_{step}" / "hf_ckpt"
    shutil.copytree(source, target, dirs_exist_ok=True)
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
