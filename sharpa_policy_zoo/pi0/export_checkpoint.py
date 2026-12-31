# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Export one checkpoint of a pi0 run as a minimal run directory that ``policy_model`` can serve.

The export holds ``pi0_run.json``, ``manifest.json`` and ``checkpoints/<step>/`` with the served weights and
norm stats, but no optimizer state or raw weights. Each served tensor is stored in the dtype the served model
holds it in, bfloat16 except norms, image embeddings and projections, so the export takes about half the
space of the float32 averages. ``EXPORT_COMPLETE`` is written last.

Example::

    python -m sharpa_policy_zoo.pi0.export_checkpoint --run_dir runs/pi0_core --step 20000 --out exports/pi0_core_20000
"""

from __future__ import annotations

import argparse
import json
import shutil
import torch
from pathlib import Path

import safetensors.torch

from sharpa_policy_zoo.pi0.d01_policy import Pi0RunConfig, build_model, make_train_config


def served_dtypes(run_dir: Path) -> dict[str, torch.dtype]:
    """Return the dtype of each state-dict tensor of the model that ``policy_model`` serves for ``run_dir``."""
    run = Pi0RunConfig.load(run_dir)
    model = build_model(make_train_config(run_dir, run).model, run, "meta")
    return {key: value.dtype for key, value in model.state_dict().items()}


def export_checkpoint(run_dir: Path, step: int, out_dir: Path) -> Path:
    """Write the served files of ``run_dir``'s checkpoint ``step`` to ``out_dir`` and return the checkpoint dir."""
    source = run_dir / "checkpoints" / str(step)
    assert (source / "model.safetensors").is_file(), f"{source} has no model.safetensors"
    assert not (out_dir / "EXPORT_COMPLETE").exists(), f"{out_dir} is already exported"
    target = out_dir / "checkpoints" / str(step)
    target.mkdir(parents=True, exist_ok=True)
    for name in ("pi0_run.json", "manifest.json"):
        shutil.copyfile(run_dir / name, out_dir / name)
    shutil.copytree(source / "assets", target / "assets", dirs_exist_ok=True)
    dtypes = served_dtypes(run_dir)
    tensors = safetensors.torch.load_file(str(source / "model.safetensors"))
    for key, tensor in tensors.items():
        tensors[key] = tensor.to(dtypes[key])
    safetensors.torch.save_file(tensors, str(target / "model.safetensors"), metadata={"format": "pt"})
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
