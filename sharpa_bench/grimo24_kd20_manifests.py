# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Write the joint and per-task training manifests of the ``grimo24_kd20_20261207`` recordings.

    .venv/bin/python -m sharpa_bench.grimo24_kd20_manifests --data_root <grimo24_kd20_20261207> --out <directory>

``joint.json`` holds all 2400 sessions of the 24 Grimo tasks and ``T01.json`` ... ``T24.json`` the 100 sessions of one
task each. Every session is a training session and no validation sessions are held out, as for the other policies.
Instructions and end rows come from the data's own ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sharpa_policy_protocol.dataset import DatasetManifest


def task_manifest(joint: DatasetManifest, task: str, task_of: dict[str, str]) -> DatasetManifest:
    """Return the sessions of ``task`` with their instructions and end rows from ``joint``."""
    sessions = [session for session in joint.train if task_of[session] == task]
    instructions = {session: joint.instructions[session] for session in sessions}
    return DatasetManifest(
        root=joint.root,
        instruction=Counter(instructions.values()).most_common(1)[0][0],
        train=sessions,
        val=[],
        instructions=instructions,
        end_rows={session: joint.end_rows[session] for session in sessions},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data_root", type=Path, required=True, help="Directory of the sessions and manifest.json")
    parser.add_argument("--out", type=Path, required=True, help="Directory for joint.json and T01.json ... T24.json")
    args = parser.parse_args(argv)
    root = args.data_root.resolve()
    joint = DatasetManifest.load(root / "manifest.json", root=root)
    assert not joint.val, "The data manifest already has validation sessions"
    task_of = {}
    for session in joint.train:
        task_of[session] = json.loads((root / session / "meta.json").read_text())["task"]["id"]
    args.out.mkdir(parents=True, exist_ok=True)
    joint.save(args.out / "joint.json")
    print(f"joint: {len(joint.train)} train sessions")
    for task in sorted(set(task_of.values())):
        manifest = task_manifest(joint, task, task_of)
        manifest.save(args.out / f"{task}.json")
        print(f"{task}: {len(manifest.train)} train sessions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
