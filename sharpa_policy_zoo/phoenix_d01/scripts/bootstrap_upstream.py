# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check out the exact external Phoenix dependency without installing packages."""

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Optional existing Git clone for offline setup")
    args = parser.parse_args()
    lock = json.loads((ROOT / "UPSTREAM.lock.json").read_text())
    destination = ROOT / lock["directory"]
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        if args.source:
            subprocess.run(
                ["git", "clone", "--no-hardlinks", "--no-checkout", str(args.source.resolve()), str(destination)],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(destination), "remote", "set-url", "origin", lock["repository"]], check=True
            )
        else:
            subprocess.run(["git", "init", str(destination)], check=True)
            subprocess.run(["git", "-C", str(destination), "remote", "add", "origin", lock["repository"]], check=True)
            subprocess.run(["git", "-C", str(destination), "fetch", "--depth=1", "origin", lock["commit"]], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", lock["commit"]], check=True)
    head = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(
        ["git", "-C", str(destination), "status", "--porcelain", "--untracked-files=no"], text=True
    )
    if head != lock["commit"] or changed:
        raise RuntimeError("Upstream must match the pinned clean checkout; existing files were not replaced")
    print(json.dumps(dict(upstream=str(destination), commit=head)))


if __name__ == "__main__":
    main()
