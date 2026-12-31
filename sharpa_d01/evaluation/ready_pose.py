# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Write a D01 robot configuration whose reset pose is the start pose of the recorded episodes.

Teleoperated episodes start from a common ready pose that differs from the D01 default reset pose by
about 1 rad in the arms and torso. Evaluating from the default pose would put every policy outside its
training distribution on the first step.
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import os
from pathlib import Path

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.spec import CORE, D01

PACKAGE_ROBOT_CONFIG = Path(__file__).resolve().parents[1] / "robot" / "robot_config.json"


def recorded_start_pose(episodes: list[Path], tolerance: float) -> dict[str, float]:
    """Return the mean first-row joint positions of ``episodes``, asserting they agree within ``tolerance`` rad."""
    starts = np.stack([EpisodeReader(path).states[0] for path in episodes])
    spread = np.abs(starts - starts.mean(axis=0)).max()
    assert spread <= tolerance, f"Episode start poses differ by up to {spread:.4f} rad"
    names = [name for key in CORE.part_keys for name in D01.part(key).joint_names]
    return dict(zip(names, starts.mean(axis=0).round(6).tolist()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, help="Dataset manifest; its train sessions found on disk are used")
    parser.add_argument(
        "--data_root", type=Path, default=None, help="Session directory, overriding the manifest's root"
    )
    parser.add_argument("--episodes", type=Path, nargs="*", default=[], help="Platform H5 files used directly")
    parser.add_argument("--tolerance", type=float, default=0.01, help="Allowed start-pose spread in rad")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    episodes = list(args.episodes)
    if args.manifest is not None:
        manifest = DatasetManifest.load(args.manifest, root=args.data_root)
        listed = [manifest.episode_path(session) for session in manifest.train]
        present = [path for path in listed if path.is_file()]
        # All sessions start from the same pose, so a part of a dataset is enough.
        assert present, f"No session of {args.manifest} is on disk below {manifest.root}; download at least one"
        print(f"Found {len(present)} of the {len(listed)} training sessions in {args.manifest}")
        episodes += present
    assert episodes, "Provide --manifest or --episodes"

    config = json.loads(PACKAGE_ROBOT_CONFIG.read_text())
    config["initial_state"]["joint_pos"].update(recorded_start_pose(episodes, args.tolerance))
    usd = Path(config["robot_usd"])
    if not usd.is_absolute():
        # Keep the USD reference valid from the output file's directory.
        usd = PACKAGE_ROBOT_CONFIG.parent / usd
        config["robot_usd"] = os.path.relpath(usd, args.out.resolve().parent)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote the start pose of {len(episodes)} episodes to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
