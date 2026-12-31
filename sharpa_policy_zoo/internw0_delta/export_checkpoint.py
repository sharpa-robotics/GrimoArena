# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Publish one training weight checkpoint with everything the policy server needs, atomically.

The export directory holds ``weights.pt`` (upstream weight payload), ``statistics.json``, ``config.yaml`` (the
resolved training config), ``d01_config.json`` (vector layout, geometry and hashes) and ``EXPORT_COMPLETE`` (the
step). A released export has the same files without the step: ``EXPORT_COMPLETE`` holds ``release`` and
``d01_config.json`` has no ``step``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import yaml
from pathlib import Path

from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.internw0_delta.contract import (
    CONTRACT_VERSION,
    UPSTREAM_COMMIT,
    ClipGeometry,
    policy_interface,
    slot_slices,
    vector_names,
    vector_units,
)

NUM_INFERENCE_STEPS = 10
"""Denoising steps of upstream RoboDojo evaluation (configs/sim_robodojo.yaml)."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 23), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_weights(run_dir: Path, step: int | None) -> tuple[Path, int]:
    """Return the weight slot for ``step`` (default: the latest) from the upstream weights manifest."""
    manifest = json.loads((Path(run_dir) / "checkpoints" / "weights" / "weights_manifest.json").read_text())
    slots = manifest["slots"]
    assert slots, "No weight checkpoint saved yet"
    entry = max(slots, key=lambda item: item["step"]) if step is None else next(s for s in slots if s["step"] == step)
    return Path(run_dir) / "checkpoints" / "weights" / entry["path"], int(entry["step"])


def export_spec(config: dict, stats_path: Path, weights: Path, step: int | None) -> dict:
    """Return the ``d01_config.json`` of a training config, its statistics and weights; no ``step`` when None."""
    train_cfg = config["data"]["train"]
    stats = json.loads(Path(stats_path).read_text())
    provenance = stats["d01"]
    track = provenance["track"]
    interface = policy_interface(track)
    merger = train_cfg["processor"]["action_state_merger"]
    assert merger["action_target_slices"] == slot_slices(track), "Training used another slot layout"
    geometry = ClipGeometry(
        num_frames=train_cfg["num_frames"],
        action_video_freq_ratio=train_cfg["action_video_freq_ratio"],
        memory_video_anchor_size=train_cfg["memory_video_anchor_size"],
        memory_recent_frame_offset=train_cfg["memory_recent_frame_offset"],
        canvas_height=train_cfg["video_size"][0],
        canvas_width=train_cfg["video_size"][1],
    )
    spec = dict(
        format="sharpa-d01-internw0-export",
        version=CONTRACT_VERSION,
        upstream_commit=UPSTREAM_COMMIT,
        step=step,
        embodiment=D01.name,
        track=track,
        action_mode=provenance["action_mode"],
        joint_names=vector_names(track),
        units=vector_units(track),
        cameras=list(interface.camera_keys),
        control_hz=D01.control_hz,
        geometry=geometry.__dict__,
        slot_slices=slot_slices(track),
        num_inference_steps=NUM_INFERENCE_STEPS,
        manifest_signature=provenance["manifest_signature"],
        statistics_sha256=sha256(stats_path),
        weights_sha256=sha256(weights),
    )
    if step is None:
        del spec["step"]
    return spec


def export(run_dir: Path, out: Path | None = None, step: int | None = None) -> Path:
    run_dir = Path(run_dir)
    out = Path(out) if out is not None else run_dir / "final"
    weights, step = select_weights(run_dir, step)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    stats_path = Path(config["data"]["train"]["pretrained_norm_stats"])
    spec = export_spec(config, stats_path, weights, step)
    tmp = out.with_name(f".{out.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy2(weights, tmp / "weights.pt")
    shutil.copy2(stats_path, tmp / "statistics.json")
    shutil.copy2(run_dir / "config.yaml", tmp / "config.yaml")
    (tmp / "d01_config.json").write_text(json.dumps(spec, indent=1) + "\n")
    (tmp / "EXPORT_COMPLETE").write_text(f"{step}\n")
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", "--run_dir", type=Path, required=True, help="Training output directory")
    parser.add_argument("--out", type=Path, default=None, help="Export directory (default: RUN_DIR/final)")
    parser.add_argument("--step", type=int, default=None, help="Saved step to export (default: latest)")
    args = parser.parse_args(argv)
    print(export(args.run_dir, args.out, args.step))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
