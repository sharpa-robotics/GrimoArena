# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Convert one checkpoint of a MolmoAct2 run to Hugging Face format as a directory that ``policy_model`` serves.

MolmoAct2's ``olmo.hf_model.convert_molmoact2_to_hf`` writes ``hf_model/``: the float32 weights, the remote code, the
processor and ``norm_stats.json`` with the D01 tag's statistics from the training config. The export also holds
``molmoact2_run.json`` and ``manifest.json``; ``EXPORT_COMPLETE`` is written last. The conversion reads the sharded
checkpoint on the CPU and needs about twice the model's float32 size (22 GB) in memory.

Example::

    python -m sharpa_policy_zoo.molmoact2.export_checkpoint --run_dir runs/molmoact2_core --step 50000 \
        --out exports/molmoact2_core_50000
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from sharpa_policy_zoo.molmoact2.d01_policy import EXPERIMENTS_DIR


def export_checkpoint(run_dir: Path, step: int, out_dir: Path, attn_implementation: str = "sdpa") -> Path:
    """Convert ``run_dir``'s checkpoint ``step`` into ``out_dir/hf_model`` and return that directory."""
    source = run_dir / "checkpoints" / f"step{step}"
    assert source.is_dir(), f"{source} does not exist"
    assert not (out_dir / "EXPORT_COMPLETE").exists(), f"{out_dir} is already exported"
    if str(EXPERIMENTS_DIR) not in sys.path:
        sys.path.insert(0, str(EXPERIMENTS_DIR))
    from olmo.hf_model.convert_molmoact2_to_hf import save
    from olmo.util import prepare_cli_environment

    prepare_cli_environment()
    target = out_dir / "hf_model"
    target.mkdir(parents=True, exist_ok=True)
    # The defaults of the converter's command line.
    save(str(source), str(target), attn_implementation, 36864, "5GB", True)
    for name in ("molmoact2_run.json", "manifest.json"):
        shutil.copyfile(run_dir / name, out_dir / name)
    (out_dir / "EXPORT_COMPLETE").write_text(json.dumps({"run": run_dir.name, "step": step}) + "\n")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    target = export_checkpoint(args.run_dir.resolve(), args.step, args.out.resolve())
    print(f"Exported {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
